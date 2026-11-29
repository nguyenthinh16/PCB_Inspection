"""Pipeline tích hợp: YOLO -> Homography -> so khớp cấu hình chuẩn -> kết quả + ảnh minh họa."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from src.detection.detector import Detection
from src.matching.component_matching import (InspectionResult, MappedDet, MatchParams, Status,
                                             match_components)
from src.reference.board import ReferenceBoard
from src.registration.homography import (AdvancedRegistrar, Registrar, RegistrationResult,
                                         scale_only_transform, warp_image, warp_points)
from src.utils.visualization import draw_on_test_image, draw_reference_view


class DetectorLike(Protocol):
    def detect(self, image_bgr: np.ndarray) -> list[Detection]: ...


@dataclass
class InspectionOutput:
    result: InspectionResult
    detections: list[Detection]
    registration: RegistrationResult | None
    H: np.ndarray
    used_homography: bool
    warning: str = ""
    annotated: np.ndarray | None = None
    reference_view: np.ndarray | None = None


class Inspector:
    def __init__(self, ref: ReferenceBoard, ref_image: np.ndarray, detector: DetectorLike,
                 params: MatchParams | None = None, registrar: Registrar | None = None):
        self.ref, self.ref_image, self.detector = ref, ref_image, detector
        self.params = params or MatchParams()
        self.registrar = registrar or Registrar(ref_image)

    @classmethod
    def from_files(cls, ref_json: str | Path, detector: DetectorLike, ref_image_path: str | Path | None = None,
                   params: MatchParams | None = None, registration_method: str = "sift") -> "Inspector":
        ref_json = Path(ref_json)
        ref = ReferenceBoard.load(ref_json)
        img_path = Path(ref_image_path) if ref_image_path else ref_json.parent / (ref.image or "")
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Không đọc được ảnh chuẩn: {img_path}")
        reg = AdvancedRegistrar(img) if registration_method == "advanced" else Registrar(img, method=registration_method)
        return cls(ref, img, detector, params, reg)

    def _recheck(self, image_bgr: np.ndarray, H: np.ndarray, dets: list[Detection],
                 result: InspectionResult) -> list[Detection]:
        """Phát hiện lại trong vùng cắt quanh các vị trí MISSING / WRONG_TYPE (ảnh được phóng to khi đưa
        vào YOLO nên bắt tốt hơn linh kiện nhỏ). Trả về detection bổ sung (tọa độ ảnh gốc)."""
        Hinv = np.linalg.inv(H)
        comp = {c.id: c for c in self.ref.components}
        Hh, Ww = image_bgr.shape[:2]
        extra: list[Detection] = []
        old_pts = warp_points(H, np.array([[d.cx, d.cy] for d in dets])) if dets else np.zeros((0, 2))
        for f in result.findings:
            if f.status not in (Status.MISSING, Status.WRONG_TYPE) or f.slot_id not in comp:
                continue
            c = comp[f.slot_id]
            m = max(1.5 * c.diag, 40)
            q = warp_points(Hinv, np.array([[c.x - m, c.y - m], [c.x + m, c.y - m],
                                            [c.x + m, c.y + m], [c.x - m, c.y + m]]))
            x1, y1 = max(int(q[:, 0].min()), 0), max(int(q[:, 1].min()), 0)
            x2, y2 = min(int(q[:, 0].max()), Ww), min(int(q[:, 1].max()), Hh)
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue
            for d in self.detector.detect(image_bgr[y1:y2, x1:x2]):
                bx = d.bbox
                nd = Detection(d.cls_id, d.cls_name, d.conf, (bx[0] + x1, bx[1] + y1, bx[2] + x1, bx[3] + y1))
                p = warp_points(H, np.array([[nd.cx, nd.cy]]))[0]
                if np.hypot(p[0] - c.x, p[1] - c.y) > 1.5 * c.diag:       # chỉ giữ detection gần vị trí đang xét
                    continue
                if any(np.hypot(p[0] - q[0], p[1] - q[1]) < 0.3 * c.diag for q in old_pts):   # trùng detection cũ
                    continue
                extra.append(nd)
        return extra

    def inspect(self, image_bgr: np.ndarray, use_homography: bool = True,
                detections: list[Detection] | None = None, draw: bool = True,
                recheck: bool = False, detect_on_aligned: bool = True) -> InspectionOutput:
        """detect_on_aligned=True (mặc định): căn chỉnh trước rồi chạy YOLO trên ảnh đã căn chỉnh (đã xoay thẳng,
        bớt phối cảnh). Cần thiết vì model nhận diện kém khi bo xoay chéo (30-60 độ). Nếu căn chỉnh thất bại hoặc
        có detections truyền sẵn (tọa độ ảnh gốc) thì dò trên ảnh gốc."""
        test_size = (image_bgr.shape[1], image_bgr.shape[0])
        reg, warning, used = None, "", False
        if use_homography:
            reg = self.registrar.register(image_bgr)
            if reg.ok:
                H, used = reg.H, True
            else:
                H = scale_only_transform(test_size, self.ref.image_size)
                warning = f"Căn chỉnh thất bại ({reg.message}) – dùng co giãn đơn giản, kết quả vị trí kém tin cậy."
        else:
            H = scale_only_transform(test_size, self.ref.image_size)

        aligned_mode = used and detect_on_aligned and detections is None
        if aligned_mode:
            work, Hm = warp_image(image_bgr, H, self.ref.image_size), np.eye(3)
            dets_w = self.detector.detect(work)
        else:
            work, Hm = image_bgr, H
            dets_w = detections if detections is not None else self.detector.detect(image_bgr)

        def run_match(ds):
            pts = warp_points(Hm, np.array([[d.cx, d.cy] for d in ds])) if ds else np.zeros((0, 2))
            mapped = [MappedDet(d.cls_name, d.conf, float(x), float(y), i)
                      for i, (d, (x, y)) in enumerate(zip(ds, pts))]
            return match_components(self.ref, mapped, self.params)

        result = run_match(dets_w)
        if recheck and detections is None and result.verdict != "PASS":
            more = self._recheck(work, Hm, dets_w, result)
            if more:
                dets_w = list(dets_w) + more
                result = run_match(dets_w)

        dets = dets_w
        if aligned_mode and dets_w:     # đưa bbox về ảnh gốc để vẽ (hộp bao của tứ giác)
            Hinv = np.linalg.inv(H)
            dets = []
            for d in dets_w:
                x1, y1, x2, y2 = d.bbox
                q = warp_points(Hinv, np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]))
                dets.append(Detection(d.cls_id, d.cls_name, d.conf,
                                      (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())))
        out = InspectionOutput(result, dets, reg, H, used, warning)
        if draw:
            out.annotated = draw_on_test_image(image_bgr, dets, result, self.ref, H)
            out.reference_view = draw_reference_view(image_bgr, H, result, self.ref)
        return out
