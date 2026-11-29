"""Sinh bộ mẫu demo: ảnh chuẩn + cấu hình + 7 ca kiểm thử (ảnh chụp lệch góc + detection mô phỏng JSON).

Chạy:  python tools/make_samples.py
Detection mô phỏng cho phép chạy demo / giao diện mà chưa cần ảnh PCB thật.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from evaluation.evaluate_inspection import inject, simulate_detections
from tools.synthetic import make_reference, random_view_H, render_view

OUT = (1280, 960)
CASES = [  # (tên, lỗi chèn, mức nghiêng)
    ("01_good_mild", None, "mild"), ("02_good_strong_tilt", None, "strong"),
    ("03_missing", "MISSING", "medium"), ("04_extra", "EXTRA", "medium"),
    ("05_wrong_type", "WRONG_TYPE", "medium"), ("06_wrong_position", "WRONG_POSITION", "medium"),
    ("07_wrong_position_strong_tilt", "WRONG_POSITION", "strong"),
]


def main():
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    ref_img, ref = make_reference(seed=2024, n_components=28, board_id="SYN_DEMO")
    cv2.imwrite(str(out / "reference.jpg"), ref_img)
    ref.save(out / "pcb_reference.json")
    cfg = dict(p_miss=0.0, p_weak=0.0, p_conf=0.0, fp=0.0, sigma=0.04)   # demo: detector gần như hoàn hảo
    rng = np.random.default_rng(99)
    truth = {}
    for name, defect, level in CASES:
        Ht = random_view_H(rng, ref.image_size, level, OUT)
        img = render_view(ref_img, Ht, OUT, rng)
        actual, gt = inject(ref, defect, rng)
        dets = simulate_detections(actual, ref.image_size, Ht, cfg, rng)
        cv2.imwrite(str(out / f"{name}.jpg"), img)
        (out / f"{name}.detections.json").write_text(json.dumps(
            [{"class": c, "conf": round(cf, 3), "bbox": [x - 14, y - 10, x + 14, y + 10]} for c, cf, x, y in dets],
            indent=1))
        truth[name] = {"injected_defect": defect, "ground_truth": gt}
    (out / "ground_truth.json").write_text(json.dumps(truth, indent=2))
    print("Đã tạo", len(CASES), "ca tại", out)


if __name__ == "__main__":
    main()
