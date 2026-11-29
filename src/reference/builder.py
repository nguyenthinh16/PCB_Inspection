"""Sinh cấu hình PCB chuẩn từ MỘT ảnh bo đúng/chuẩn bằng detector.

Kết quả chỉ là bản nháp: người dùng PHẢI mở ảnh `*_preview.jpg` đối chiếu bo thật rồi sửa JSON
(xóa detection sai, thêm linh kiện bị sót, sửa loại, đổi ID theo sơ đồ mạch).
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.detection.detector import Detection
from src.reference.board import Component, ID_PREFIX, ReferenceBoard


def build_reference(img: np.ndarray, dets: list[Detection], board_id: str = "PCB_01",
                    conf_thr: float = 0.5, image_name: str = "reference.jpg") -> ReferenceBoard:
    keep = [d for d in dets if d.conf >= conf_thr]
    # thứ tự đọc: nhóm theo hàng (làm tròn theo chiều cao trung vị) rồi trái -> phải
    if keep:
        row_h = max(8.0, float(np.median([d.h for d in keep])))
        keep.sort(key=lambda d: (round(d.cy / row_h), d.cx))
    counters: dict[str, int] = defaultdict(int)
    comps = []
    for d in keep:
        pre = ID_PREFIX.get(d.cls_name, "X")
        counters[pre] += 1
        comps.append(Component(f"{pre}{counters[pre]}", d.cls_name, d.cx, d.cy, d.w, d.h))
    return ReferenceBoard(board_id, (img.shape[1], img.shape[0]), comps, image=image_name,
                          notes="Bản nháp tự sinh từ detector - cần kiểm tra thủ công.")


def save_reference(ref: ReferenceBoard, img: np.ndarray, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / (ref.image or "reference.jpg")), img)
    prev = img.copy()
    for c in ref.components:
        p1 = (int(c.x - c.w / 2), int(c.y - c.h / 2)); p2 = (int(c.x + c.w / 2), int(c.y + c.h / 2))
        cv2.rectangle(prev, p1, p2, (0, 200, 0), 2)
        cv2.putText(prev, f"{c.id}", (p1[0], max(p1[1] - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.imwrite(str(out_dir / "reference_preview.jpg"), prev)
    jpath = out_dir / "pcb_reference.json"
    ref.save(jpath)
    return jpath
