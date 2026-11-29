"""Vẽ kết quả kiểm tra lên ảnh."""
from __future__ import annotations

import cv2
import numpy as np

from src.matching.component_matching import Finding, InspectionResult, Status
from src.reference.board import ReferenceBoard
from src.registration.homography import warp_image, warp_points

COLORS = {  # BGR
    Status.PASS: (80, 180, 60), Status.MISSING: (0, 0, 230), Status.EXTRA: (0, 140, 255),
    Status.WRONG_TYPE: (200, 0, 200), Status.WRONG_POSITION: (230, 120, 0),
    Status.UNCERTAIN: (0, 200, 220),
}


def _label(img, text, org, color, scale=0.45):
    (w, h), b = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y - h - b - 2), (x + w + 4, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - b), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_on_test_image(img: np.ndarray, dets, result: InspectionResult, ref: ReferenceBoard,
                       H: np.ndarray, show_pass: bool = True) -> np.ndarray:
    """Vẽ bbox theo trạng thái trên ảnh gốc; vị trí THIẾU được chiếu ngược bằng H^-1."""
    out = img.copy()
    thick = max(1, int(round(max(out.shape[:2]) / 700)))
    Hinv = np.linalg.inv(H)
    for f in result.findings:
        if f.status == Status.PASS and not show_pass:
            continue
        col = COLORS[f.status]
        if f.det_index is not None and 0 <= f.det_index < len(dets):
            x1, y1, x2, y2 = map(int, dets[f.det_index].bbox)
            cv2.rectangle(out, (x1, y1), (x2, y2), col, thick)
            tag = f.slot_id or "EXTRA"
            if f.status != Status.PASS:
                tag += f" {f.status.value}"
            _label(out, tag, (x1, max(y1, 14)), col)
        elif f.status == Status.MISSING:
            c = next(c for c in ref.components if c.id == f.slot_id)
            corners = np.array([[c.x - c.w / 2, c.y - c.h / 2], [c.x + c.w / 2, c.y - c.h / 2],
                                [c.x + c.w / 2, c.y + c.h / 2], [c.x - c.w / 2, c.y + c.h / 2]])
            q = warp_points(Hinv, corners).astype(np.int32)
            cv2.polylines(out, [q], True, col, thick, cv2.LINE_AA)
            cv2.line(out, tuple(q[0]), tuple(q[2]), col, thick, cv2.LINE_AA)
            cv2.line(out, tuple(q[1]), tuple(q[3]), col, thick, cv2.LINE_AA)
            _label(out, f"{f.slot_id} MISSING", q.min(axis=0), col)
    return out


def draw_reference_view(img: np.ndarray, H: np.ndarray, result: InspectionResult,
                        ref: ReferenceBoard) -> np.ndarray:
    """Ảnh kiểm tra đã warp về hệ tọa độ chuẩn, phủ các vị trí chuẩn + trạng thái."""
    W, Ht = ref.image_size
    out = warp_image(img, H, (W, Ht))
    comp = {c.id: c for c in ref.components}
    for f in result.findings:
        col = COLORS[f.status]
        if f.slot_id in comp:
            c = comp[f.slot_id]
            p1 = (int(c.x - c.w / 2), int(c.y - c.h / 2)); p2 = (int(c.x + c.w / 2), int(c.y + c.h / 2))
            cv2.rectangle(out, p1, p2, col, 2)
            if f.status != Status.PASS:
                _label(out, f"{f.slot_id} {f.status.value}", p1, col)
            if f.det_xy is not None and f.status in (Status.WRONG_POSITION, Status.WRONG_TYPE, Status.UNCERTAIN):
                cv2.arrowedLine(out, (int(c.x), int(c.y)), (int(f.det_xy[0]), int(f.det_xy[1])), col, 2)
        elif f.status == Status.EXTRA:
            x, y = map(int, f.det_xy)
            cv2.drawMarker(out, (x, y), col, cv2.MARKER_TILTED_CROSS, 20, 2)
            _label(out, f"EXTRA {f.found_type}", (x + 6, y), col)
    return out
