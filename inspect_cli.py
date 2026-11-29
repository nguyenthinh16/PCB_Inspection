"""Kiểm tra một ảnh PCB từ dòng lệnh.

Ví dụ (model thật):
    python inspect_cli.py --image test.jpg --ref samples/pcb_reference.json --weights models/best.pt
Ví dụ (detection mô phỏng):
    python inspect_cli.py --image samples/03_missing.jpg --ref samples/pcb_reference.json \
        --detections samples/03_missing.detections.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import cv2
import pandas as pd

from src.matching.component_matching import MatchParams
from src.pipeline import Inspector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ref", required=True, help="pcb_reference.json (ảnh chuẩn nằm cạnh file này)")
    ap.add_argument("--weights", default=str(ROOT / "models/best.pt"))
    ap.add_argument("--detections", help="JSON detection (bỏ qua YOLO)")
    ap.add_argument("--no-homography", action="store_true")
    ap.add_argument("--registration", default="advanced", choices=["sift", "orb", "advanced"])
    ap.add_argument("--detect-original", action="store_true", help="chạy YOLO trên ảnh gốc thay vì ảnh đã căn chỉnh")
    ap.add_argument("--recheck", action="store_true", help="phát hiện lại quanh vị trí nghi thiếu/sai loại")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--tol", type=float, default=0.5)
    ap.add_argument("--out", default="results/inspection_out")
    a = ap.parse_args()

    dets = None
    if a.detections:
        from src.detection.json_detector import load_detections
        dets = load_detections(a.detections)
        detector = None
    else:
        from src.detection.detector import YoloDetector
        detector = YoloDetector(a.weights)
    ins = Inspector.from_files(a.ref, detector, params=MatchParams(conf_thr=a.conf, tol_ratio=a.tol),
                              registration_method=a.registration)
    img = cv2.imread(a.image)
    out = ins.inspect(img, use_homography=not a.no_homography, detections=dets, recheck=a.recheck,
                      detect_on_aligned=not a.detect_original)

    outdir = Path(a.out); outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    cv2.imwrite(str(outdir / f"{stem}_annotated.jpg"), out.annotated)
    cv2.imwrite(str(outdir / f"{stem}_reference_view.jpg"), out.reference_view)
    pd.DataFrame([f.to_row() for f in out.result.findings]).to_csv(outdir / f"{stem}_findings.csv", index=False)
    print("VERDICT:", out.result.verdict, out.result.summary())
    if out.registration:
        print("Registration:", json.dumps(out.registration.summary()))
    if out.warning:
        print("CẢNH BÁO:", out.warning)
    for f in out.result.findings:
        if f.status.value != "PASS":
            print(" -", f.status.value, "|", f.describe())
    print(pd.DataFrame(out.result.count_table()).to_string(index=False))
    print("Đã ghi kết quả vào", outdir)


if __name__ == "__main__":
    main()
