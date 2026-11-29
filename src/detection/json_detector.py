"""Detector 'giả' đọc detection từ file JSON: dùng cho demo/kiểm thử khi chưa có ảnh PCB thật."""
from __future__ import annotations

import json
from pathlib import Path

from src.detection.detector import Detection
from src.reference.board import load_class_names


def load_detections(path: str | Path) -> list[Detection]:
    names = load_class_names()
    out = []
    for d in json.loads(Path(path).read_text()):
        cid = names.index(d["class"]) if d["class"] in names else -1
        out.append(Detection(cid, d["class"], float(d["conf"]), tuple(d["bbox"])))
    return out
