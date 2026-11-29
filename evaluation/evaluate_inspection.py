"""Đánh giá toàn luồng kiểm tra lỗi bằng MÔ PHỎNG (stress test có kiểm soát).

Mỗi mẫu: bo mô phỏng -> chụp lại ở góc khác (H_true) -> Homography ước lượng THẬT từ ảnh bằng SIFT ->
detection được MÔ PHỎNG (nhiễu vị trí, bỏ sót, nhầm lớp, dương tính giả) -> match_components THẬT.
Lỗi được chèn có nhãn đúng (ground truth) nên tính được precision/recall theo từng loại lỗi.

QUAN TRỌNG: tham số "chất lượng detector" (p_miss, p_conf, ...) là GIẢ ĐỊNH, không đo từ model thật.
Kết quả cho biết logic và Homography chịu được mức nhiễu nào; muốn số liệu thật phải chạy bằng ảnh thật.
"""
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.matching.component_matching import (DEFAULT_CONFUSABLE, MappedDet, MatchParams, Status,
                                             match_components)
from src.reference.board import Component, ReferenceBoard
from src.registration.homography import Registrar, scale_only_transform, warp_points
from tools.synthetic import SIZES, TYPES, make_reference, random_view_H, render_view

OUT = (1280, 960)
PRESETS = {  # GIẢ ĐỊNH chất lượng detector (đã trừ phần "yếu được xác nhận lại")
    "good":    dict(p_miss=0.02, p_weak=0.6, p_conf=0.01, fp=0.01, sigma=0.05),
    "typical": dict(p_miss=0.06, p_weak=0.6, p_conf=0.04, fp=0.03, sigma=0.08),
    "poor":    dict(p_miss=0.12, p_weak=0.5, p_conf=0.08, fp=0.06, sigma=0.12),
}
DEFECTS = ["MISSING", "EXTRA", "WRONG_TYPE", "WRONG_POSITION"]
SHIFT_RANGE = (0.7, 1.6)       # độ dịch lỗi vị trí, đơn vị = đường chéo bbox chuẩn (cố định khi quét ngưỡng)
CONFUSABLE = {t: [o for g in DEFAULT_CONFUSABLE if t in g for o in g if o != t] for t in TYPES}


def inject(ref: ReferenceBoard, defect: str | None, rng):
    """Trả về (danh sách linh kiện THỰC TẾ trên bo, ground-truth lỗi [(status, slot_id)])."""
    actual = [Component(**vars(c)) for c in ref.components]
    gt = []
    if defect is None:
        return actual, gt
    i = int(rng.integers(len(actual)))
    c = actual[i]
    if defect == "MISSING":
        actual.pop(i); gt.append(("MISSING", c.id))
    elif defect == "WRONG_TYPE":
        pool = [t for t in TYPES if t != c.type and t not in CONFUSABLE[c.type]]
        c.type = str(rng.choice(pool)); gt.append(("WRONG_TYPE", c.id))
    elif defect == "WRONG_POSITION":
        d = rng.uniform(*SHIFT_RANGE) * c.diag; a = rng.uniform(0, 2 * math.pi)
        c.x += d * math.cos(a); c.y += d * math.sin(a); gt.append(("WRONG_POSITION", c.id))
    elif defect == "EXTRA":
        for _ in range(200):
            t = str(rng.choice(TYPES)); w, h = SIZES[t]
            x, y = rng.uniform(80, ref.image_size[0] - 80), rng.uniform(80, ref.image_size[1] - 80)
            if all(math.hypot(x - o.x, y - o.y) > 0.9 * (o.diag + math.hypot(w, h)) / 2 + 20 for o in ref.components):
                actual.append(Component("EXTRA", t, x, y, w, h)); gt.append(("EXTRA", None)); break
    return actual, gt


def simulate_detections(actual, ref_size, H_true, cfg, rng):
    """Detection mô phỏng trong hệ tọa độ ẢNH CHỤP (như detector thật sẽ trả về)."""
    dets = []   # (cls, conf, x_test, y_test)
    for c in actual:
        x = c.x + rng.normal(0, cfg["sigma"] * c.diag); y = c.y + rng.normal(0, cfg["sigma"] * c.diag)
        cls, conf = c.type, float(rng.beta(8, 1.5))
        if rng.random() < cfg["p_miss"]:
            if rng.random() < cfg["p_weak"]:
                conf = float(rng.uniform(0.10, 0.30))
            else:
                continue
        elif rng.random() < cfg["p_conf"] and CONFUSABLE[c.type]:
            cls, conf = str(rng.choice(CONFUSABLE[c.type])), float(rng.uniform(0.35, 0.75))
        tx, ty = warp_points(H_true, np.array([[x, y]]))[0]
        dets.append((cls, conf, float(tx), float(ty)))
    for _ in range(rng.poisson(cfg["fp"] * len(actual))):
        x, y = rng.uniform(60, ref_size[0] - 60), rng.uniform(60, ref_size[1] - 60)
        conf = float(rng.uniform(0.35, 0.6)) if rng.random() < 0.3 else float(rng.uniform(0.10, 0.35))
        tx, ty = warp_points(H_true, np.array([[x, y]]))[0]
        dets.append((str(rng.choice(TYPES)), conf, float(tx), float(ty)))
    return dets


def run_inspection(ref, dets, H, params):
    pts = warp_points(H, np.array([[d[2], d[3]] for d in dets])) if dets else np.zeros((0, 2))
    mapped = [MappedDet(d[0], d[1], float(p[0]), float(p[1]), i) for i, (d, p) in enumerate(zip(dets, pts))]
    return match_components(ref, mapped, params)


def score(res, gt, ref):
    """So findings dự đoán với ground truth. Trả về dict status -> (tp, fp, fn) và loc_err cho lỗi đúng."""
    pred = [(f.status.value, f.slot_id) for f in res.findings if f.status.value in DEFECTS]
    out = {d: [0, 0, 0] for d in DEFECTS}
    gt_left = list(gt)
    for p in pred:
        key = p if p[0] != "EXTRA" else ("EXTRA", None)
        if key in gt_left:
            gt_left.remove(key); out[p[0]][0] += 1
        else:
            out[p[0]][1] += 1
    for g in gt_left:
        out[g[0]][2] += 1
    return out


def main(views_per_level=6, repeats=4):
    rng = np.random.default_rng(7)
    recs, base_rows = [], []
    params_default = MatchParams()
    sweep = [0.3, 0.5, 0.7, 1.0]
    for b in range(3):
        ref_img, ref = make_reference(seed=200 + b, n_components=30)
        reg = Registrar(ref_img, "sift")
        for level in ("mild", "medium", "strong"):
            for v in range(views_per_level):
                Ht = random_view_H(rng, ref.image_size, level, OUT)
                img = render_view(ref_img, Ht, OUT, rng)
                r = reg.register(img)
                H_est = r.H if r.ok else scale_only_transform(OUT, ref.image_size)
                H_none = scale_only_transform(OUT, ref.image_size)
                for preset, cfg in PRESETS.items():
                    for rep in range(repeats):
                        for defect in [None] + DEFECTS:
                            actual, gt = inject(ref, defect, rng)
                            dets = simulate_detections(actual, ref.image_size, Ht, cfg, rng)
                            for mode, H in (("homography", H_est), ("no_alignment", H_none)):
                                for tr in (sweep if (mode == "homography" and preset == "typical") else [0.5]):
                                    p = MatchParams(tol_ratio=tr)
                                    res = run_inspection(ref, dets, H, p)
                                    sc = score(res, gt, ref)
                                    recs.append(dict(preset=preset, mode=mode, level=level, defect=defect or "NONE",
                                                     tol=tr, verdict=res.verdict, reg_ok=r.ok,
                                                     **{f"{d}_{k}": sc[d][i] for d in DEFECTS
                                                        for i, k in enumerate(("tp", "fp", "fn"))}))
    df = pd.DataFrame(recs)
    df.to_csv(ROOT / "results/tables/inspection_raw.csv", index=False)

    def prf(sub):
        rows = {}
        for d in DEFECTS:
            tp, fp, fn = sub[f"{d}_tp"].sum(), sub[f"{d}_fp"].sum(), sub[f"{d}_fn"].sum()
            P = tp / (tp + fp) if tp + fp else float("nan"); R = tp / (tp + fn) if tp + fn else float("nan")
            F = 2 * P * R / (P + R) if P + R else float("nan")
            rows[d] = (P, R, F)
        return rows

    def board_level(sub):
        good = sub[sub.defect == "NONE"]; bad = sub[sub.defect != "NONE"]
        return dict(good_boards=len(good), false_alarm_FAIL=(good.verdict == "FAIL").mean(),
                    review=(good.verdict == "REVIEW").mean(), defective_boards=len(bad),
                    defect_flagged=(bad.verdict != "PASS").mean())

    base = df[df.tol == 0.5]
    # Bảng 1: có/không căn chỉnh x chất lượng detector (mọi mức nghiêng)
    rows = []
    for (preset, mode), sub in base.groupby(["preset", "mode"]):
        r = dict(preset=preset, mode=mode, **board_level(sub))
        for d, (P, R, F) in prf(sub).items():
            r[f"{d}_F1"] = F
        rows.append(r)
    t1 = pd.DataFrame(rows).round(3)
    t1.to_csv(ROOT / "results/tables/inspection_summary.csv", index=False)
    # Bảng 2: chi tiết P/R/F1 theo loại lỗi (typical, homography)
    rows = []
    sub = base[(base.preset == "typical") & (base["mode"] == "homography")]
    for d, (P, R, F) in prf(sub).items():
        rows.append(dict(defect=d, precision=P, recall=R, F1=F))
    t2 = pd.DataFrame(rows).round(3); t2.to_csv(ROOT / "results/tables/inspection_per_defect_typical.csv", index=False)
    # Bảng 3: theo mức nghiêng (typical, homography vs không)
    rows = []
    for (mode, level), sub in base[base.preset == "typical"].groupby(["mode", "level"]):
        rows.append(dict(mode=mode, level=level, **board_level(sub)))
    t3 = pd.DataFrame(rows).round(3); t3.to_csv(ROOT / "results/tables/inspection_by_viewpoint.csv", index=False)
    # Bảng 4: quét dung sai vị trí
    rows = []
    for tr, sub in df[(df.preset == "typical") & (df["mode"] == "homography")].groupby("tol"):
        P, R, F = prf(sub)["WRONG_POSITION"]
        rows.append(dict(tol_ratio=tr, WRONG_POSITION_recall=R, WRONG_POSITION_precision=P,
                         false_alarm_FAIL=board_level(sub)["false_alarm_FAIL"]))
    t4 = pd.DataFrame(rows).round(3); t4.to_csv(ROOT / "results/tables/inspection_tolerance_sweep.csv", index=False)
    for name, t in [("Tong hop theo chat luong detector & can chinh", t1), ("P/R/F1 theo loai loi (typical + homography)", t2),
                    ("Theo muc nghieng (typical)", t3), ("Quet dung sai vi tri (typical + homography)", t4)]:
        print("\n==", name); print(t.to_string(index=False))

    # hình: false alarm & phát hiện lỗi theo preset, homography vs không
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    pres = list(PRESETS)
    for ax, (col, ttl) in zip(axs, [("false_alarm_FAIL", "False alarm on good boards"),
                                    ("defect_flagged", "Defective boards flagged")]):
        for mode, c, lab in [("homography", "#1f6fb2", "Homography"), ("no_alignment", "#8c8c8c", "No alignment")]:
            y = [t1[(t1.preset == p) & (t1["mode"] == mode)][col].iloc[0] for p in pres]
            ax.plot(pres, y, "o-", color=c, lw=2, label=lab)
        ax.set_title(ttl, fontsize=10); ax.set_ylim(0, 1.02); ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25); ax.set_xlabel("Assumed detector quality")
    axs[0].set_ylabel("Fraction of boards"); axs[0].legend(frameon=False)
    fig.suptitle("Simulated inspection stress test (detector noise is assumed, not measured)", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/inspection_simulation.png", dpi=150)


if __name__ == "__main__":
    main()
