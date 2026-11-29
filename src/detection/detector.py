"""Bọc model YOLOv8 (best.pt, 19 lớp) thành giao diện đơn giản cho toàn hệ thống."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class Detection:
    cls_id: int
    cls_name: str
    conf: float
    bbox: tuple[float, float, float, float]   # x1, y1, x2, y2 trong ảnh đầu vào

    @property
    def cx(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2

    @property
    def cy(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def w(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def h(self) -> float:
        return self.bbox[3] - self.bbox[1]


class YoloDetector:
    """Phát hiện linh kiện bằng YOLOv8.

    conf thấp (mặc định 0.10) là CỐ Ý: module matching dùng hai ngưỡng
    (xem MatchParams.conf_thr / conf_low) nên cần giữ cả detection yếu.
    tile > 0: cắt ảnh lớn thành các ô tile x tile (chồng lấp overlap) rồi gộp bằng NMS,
    giúp bắt linh kiện nhỏ khi ảnh độ phân giải cao.
    """

    def __init__(self, weights: str | Path, imgsz: int = 640, conf: float = 0.10,
                 iou: float = 0.6, max_det: int = 500, device: str | None = None,
                 tile: int = 0, overlap: float = 0.2):
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.names = self.model.names
        self.imgsz, self.conf, self.iou = imgsz, conf, iou
        self.max_det, self.device = max_det, device
        self.tile, self.overlap = tile, overlap

    def _predict(self, img: np.ndarray, dx: int = 0, dy: int = 0) -> list[Detection]:
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 max_det=self.max_det, device=self.device, verbose=False)[0]
        out = []
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cid = int(b.cls[0])
            out.append(Detection(cid, self.names[cid], float(b.conf[0]),
                                 (x1 + dx, y1 + dy, x2 + dx, y2 + dy)))
        return out

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        H, W = image_bgr.shape[:2]
        if not self.tile or max(H, W) <= self.tile:
            return self._predict(image_bgr)
        step = int(self.tile * (1 - self.overlap))
        dets: list[Detection] = []
        for y in range(0, max(H - self.tile, 0) + step, step):
            for x in range(0, max(W - self.tile, 0) + step, step):
                x0, y0 = min(x, max(W - self.tile, 0)), min(y, max(H - self.tile, 0))
                dets += self._predict(image_bgr[y0:y0 + self.tile, x0:x0 + self.tile], x0, y0)
        return nms(dets, self.iou)


def nms(dets: Sequence[Detection], iou_thr: float = 0.6) -> list[Detection]:
    """NMS theo từng lớp (gộp kết quả các ô tile)."""
    import torch
    from torchvision.ops import batched_nms
    if not dets:
        return []
    boxes = torch.tensor([d.bbox for d in dets], dtype=torch.float32)
    scores = torch.tensor([d.conf for d in dets], dtype=torch.float32)
    cls = torch.tensor([d.cls_id for d in dets])
    keep = batched_nms(boxes, scores, cls, iou_thr).tolist()
    return [dets[i] for i in keep]
