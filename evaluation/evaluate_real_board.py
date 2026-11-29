"""Đánh giá toàn luồng trên ẢNH PCB THẬT của nhóm (real_board/reference.jpg) với MODEL THẬT.

Dữ liệu kiểm thử được sinh từ ảnh thật đó:
  * "good": ảnh bo nguyên bản bị biến đổi hình học (xoay/nghiêng/tỉ lệ) + đổi sáng/nhiễu/mờ.
  * "defect": ảnh bo bị CHỈNH SỬA ẢNH để tạo lỗi (xóa linh kiện bằng inpaint, dán thêm linh kiện, dời linh kiện,
    đổi loại bằng cách dán linh kiện khác) rồi cũng biến đổi hình học.

GIỚI HẠN: mọi ảnh đều xuất phát từ CÙNG MỘT bức ảnh (cùng ánh sáng, cùng bo, không thị sai thật, lỗi là chỉnh sửa
ảnh). Vì vậy kết quả lạc quan hơn so với chụp lại bo thật nhiều lần ở góc khác. Đây vẫn là phép đo thật cho detector
và logic ghép trên ảnh PCB thật.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd

from evaluation.registration_eval_team import photometric, render, similarity, tilt
from src.detection.detector import YoloDetector
from src.matching.component_matching import MatchParams
from src.pipeline import Inspector
from src.reference.board import ReferenceBoard

REAL = ROOT / "real_board"
DEFECTS = ["MISSING", "EXTRA", "WRONG_TYPE", "WRONG_POSITION"]
ALIGNED = True   # chạy YOLO trên ảnh đã căn chỉnh (đặt False để đo cách cũ: dò trên ảnh gốc)


def box(c, pad=4):
    return (int(c.x - c.w / 2 - pad), int(c.y - c.h / 2 - pad), int(c.x + c.w / 2 + pad), int(c.y + c.h / 2 + pad))


def erase(img, b):
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.rectangle(m, (b[0], b[1]), (b[2], b[3]), 255, -1)
    return cv2.inpaint(img, m, 9, cv2.INPAINT_TELEA)


def is_board_free(img, x, y, w, h, comps, ignore=None):
    x1, y1, x2, y2 = int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)
    H, W = img.shape[:2]
    if x1 < 150 or y1 < 120 or x2 > W - 150 or y2 > H - 150:
        return False
    for c in comps:
        if c.id != ignore and math.hypot(x - c.x, y - c.y) < 0.8 * (math.hypot(w, h) + c.diag) / 2 + 25:
            return False
    p = img[y1:y2, x1:x2]
    hsv = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] > 35) & (hsv[..., 0] < 95) & (hsv[..., 1] > 70)).mean()
    return green > 0.9 and cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).std() < 22


def make_defect(img, ref, defect, rng):
    """Trả về (ảnh lỗi, ground-truth [(status, slot_id)]) hoặc None nếu không dựng được."""
    comps = ref.components
    small = [c for c in comps if c.type in ("Resistor", "Capacitor")]
    img = img.copy()
    c = small[int(rng.integers(len(small)))]
    b = box(c)
    if defect == "MISSING":
        return erase(img, b), [("MISSING", c.id)]
    if defect == "EXTRA":
        for _ in range(400):
            x, y = rng.uniform(150, img.shape[1] - 150), rng.uniform(120, img.shape[0] - 150)
            if is_board_free(img, x, y, c.w + 8, c.h + 8, comps):
                patch = img[b[1]:b[3], b[0]:b[2]].copy()
                ph, pw = patch.shape[:2]
                x1, y1 = int(x - pw / 2), int(y - ph / 2)
                img[y1:y1 + ph, x1:x1 + pw] = patch
                return img, [("EXTRA", None)]
        return None
    if defect == "WRONG_TYPE":
        other = [o for o in small if o.type != c.type]
        o = other[int(rng.integers(len(other)))]
        ob = box(o)
        patch = cv2.resize(img[ob[1]:ob[3], ob[0]:ob[2]], (b[2] - b[0], b[3] - b[1]))
        img[b[1]:b[3], b[0]:b[2]] = patch
        return img, [("WRONG_TYPE", c.id)]
    if defect == "WRONG_POSITION":
        patch = img[b[1]:b[3], b[0]:b[2]].copy()
        clean = erase(img, b)
        for _ in range(400):
            d = rng.uniform(1.0, 1.5) * c.diag; a = rng.uniform(0, 2 * math.pi)
            x, y = c.x + d * math.cos(a), c.y + d * math.sin(a)
            if is_board_free(clean, x, y, c.w + 8, c.h + 8, comps, ignore=c.id):
                ph, pw = patch.shape[:2]
                x1, y1 = int(x - pw / 2), int(y - ph / 2)
                clean[y1:y1 + ph, x1:x1 + pw] = patch
                return clean, [("WRONG_POSITION", c.id)]
        return None


def random_view(img, rng):
    h, w = img.shape[:2]
    G = (tilt(w, h, rng.uniform(0.02, 0.10), rng)
         @ similarity(w, h, w, h, angle=rng.uniform(-180, 180), scale=rng.uniform(0.7, 1.05),
                      tx=rng.uniform(-50, 50), ty=rng.uniform(-50, 50)))
    out = render(img, G, (w, h))
    return photometric(out, rng, brightness=rng.uniform(-25, 25), contrast=rng.uniform(0.8, 1.2),
                       noise=rng.uniform(0, 6), blur=rng.uniform(0, 1.0))


def main(n_good=20, n_per_defect=8, method="advanced"):
    rng = np.random.default_rng(2024)
    img = cv2.imread(str(REAL / "reference.jpg"))
    ref = ReferenceBoard.load(REAL / "pcb_reference.json")
    det = YoloDetector(ROOT / "models/best.pt", imgsz=1280)
    ins = Inspector.from_files(REAL / "pcb_reference.json", det, params=MatchParams(), registration_method=method)

    jobs = [("NONE", img, [])] * n_good
    for d in DEFECTS:
        k = 0
        while k < n_per_defect:
            r = make_defect(img, ref, d, rng)
            if r is not None:
                jobs.append((d, r[0], r[1])); k += 1
    rows = []
    for i, (kind, base, gt) in enumerate(jobs):
        view = random_view(base, rng)
        out = ins.inspect(view, draw=False, detect_on_aligned=ALIGNED)
        res = out.result
        pred = [(f.status.value, f.slot_id) for f in res.findings if f.status.value in DEFECTS]
        gt_left = list(gt); tp = 0; extra = []
        for p in pred:
            key = p if p[0] != "EXTRA" else ("EXTRA", None)
            if key in gt_left:
                gt_left.remove(key); tp += 1
            else:
                extra.append(p)
        rows.append(dict(i=i, kind=kind, verdict=res.verdict, reg_ok=out.used_homography,
                         reg_inliers=out.registration.n_inliers if out.registration else 0,
                         n_det=len(out.detections), tp=tp, fn=len(gt_left), spurious=len(extra),
                         spurious_detail=";".join(f"{a}:{b}" for a, b in extra),
                         pass_count=res.summary()["PASS"], uncertain=res.summary()["UNCERTAIN"]))
        print(i, kind, res.verdict, "reg" if out.used_homography else "REG-FAIL", "tp", tp, "fn", len(gt_left),
              "spurious", extra, flush=True)
    df = pd.DataFrame(rows)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / f"results/tables/real_board_{method}_{"aligned" if ALIGNED else "original"}.csv", index=False)

    good = df[df.kind == "NONE"]; bad = df[df.kind != "NONE"]
    summ = {"images_good": len(good), "good_PASS": int((good.verdict == "PASS").sum()),
            "good_REVIEW": int((good.verdict == "REVIEW").sum()), "good_FAIL": int((good.verdict == "FAIL").sum()),
            "good_mean_spurious_findings": round(good.spurious.mean(), 2),
            "registration_ok_%": round(100 * df.reg_ok.mean(), 1),
            "mean_slots_PASS_of_67": round(df.pass_count.mean(), 1)}
    per = []
    for d in DEFECTS:
        s = df[df.kind == d]
        per.append(dict(defect=d, n=len(s), found=int(s.tp.sum()), recall=round(s.tp.sum() / len(s), 3),
                        boards_with_extra_findings=int((s.spurious > 0).sum()),
                        mean_spurious=round(s.spurious.mean(), 2)))
    pd.DataFrame(per).to_csv(ROOT / f"results/tables/real_board_per_defect_{method}_{"aligned" if ALIGNED else "original"}.csv", index=False)
    (ROOT / f"results/tables/real_board_summary_{method}_{"aligned" if ALIGNED else "original"}.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2)); print(pd.DataFrame(per).to_string(index=False))


if __name__ == "__main__":
    method = sys.argv[1] if len(sys.argv) > 1 else "advanced"
    if len(sys.argv) > 2 and sys.argv[2] == "original":
        ALIGNED = False
    main(method=method)
