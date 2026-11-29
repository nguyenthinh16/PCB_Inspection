"""Đánh giá căn chỉnh ảnh: sai số vị trí (pixel, hệ tọa độ chuẩn) khi biết đúng H_true.

So sánh: SIFT+RANSAC | ORB+RANSAC | không căn chỉnh (chỉ co giãn) theo mức nghiêng mild/medium/strong.
Dữ liệu: bo mô phỏng (tools/synthetic.py) -> kết quả là CẬN TRÊN của chất lượng trên ảnh thật.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.registration.homography import Registrar, scale_only_transform, warp_points
from tools.synthetic import make_reference, random_view_H, render_view

N_BOARDS, VIEWS_PER_LEVEL, OUT = 3, 10, (1280, 960)


def main():
    rows = []
    rng = np.random.default_rng(123)
    for b in range(N_BOARDS):
        ref_img, ref = make_reference(seed=100 + b)
        pts = np.array([[c.x, c.y] for c in ref.components])
        regs = {"SIFT": Registrar(ref_img, "sift"), "ORB": Registrar(ref_img, "orb")}
        for level in ("mild", "medium", "strong"):
            for v in range(VIEWS_PER_LEVEL):
                Ht = random_view_H(rng, ref.image_size, level, OUT)
                img = render_view(ref_img, Ht, OUT, rng)
                test_pts = warp_points(Ht, pts)
                for name, reg in regs.items():
                    r = reg.register(img)
                    if r.H is not None and r.ok:
                        err = np.linalg.norm(warp_points(r.H, test_pts) - pts, axis=1)
                        rows.append(dict(board=b, level=level, method=name, ok=True, mean_err=err.mean(),
                                         max_err=err.max(), inliers=r.n_inliers, rmse_inl=r.reproj_rmse))
                    else:
                        rows.append(dict(board=b, level=level, method=name, ok=False, mean_err=np.nan,
                                         max_err=np.nan, inliers=r.n_inliers, rmse_inl=np.nan))
                S = scale_only_transform(OUT, ref.image_size)
                err = np.linalg.norm(warp_points(S, test_pts) - pts, axis=1)
                rows.append(dict(board=b, level=level, method="No alignment", ok=True, mean_err=err.mean(),
                                 max_err=err.max(), inliers=0, rmse_inl=np.nan))
    df = pd.DataFrame(rows)
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results/tables/registration_raw.csv", index=False)
    g = df.groupby(["level", "method"])
    tab = pd.DataFrame({
        "n": g.size(), "success_rate_%": g["ok"].mean() * 100,
        "mean_err_px": g["mean_err"].mean(), "median_err_px": g["mean_err"].median(),
        "p95_err_px": g["mean_err"].quantile(0.95), "max_err_px": g["max_err"].max(),
        "mean_inliers": g["inliers"].mean()}).round(2)
    order = {"mild": 0, "medium": 1, "strong": 2}
    tab = tab.reset_index().sort_values(["level", "method"], key=lambda s: s.map(order) if s.name == "level" else s)
    tab.to_csv(ROOT / "results/tables/registration_summary.csv", index=False)
    print(tab.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 4))
    lv = ["mild", "medium", "strong"]
    for m, c in [("SIFT", "#1f6fb2"), ("ORB", "#e08a1e"), ("No alignment", "#8c8c8c")]:
        y = [df[(df.level == l) & (df.method == m)].mean_err.mean() for l in lv]
        ax.plot(lv, y, "o-", color=c, lw=2, label=m)
        ax.annotate(m, (2, y[2]), xytext=(6, 0), textcoords="offset points", color=c, va="center", fontsize=9)
    ax.set_yscale("log"); ax.set_ylabel("Mean landmark error (px, log)"); ax.set_xlabel("Viewpoint difficulty")
    ax.set_title("Registration error vs viewpoint (synthetic boards)")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", alpha=.25)
    ax.set_xlim(-0.1, 2.5)
    fig.tight_layout(); fig.savefig(ROOT / "results/figures/registration_error.png", dpi=150)


if __name__ == "__main__":
    main()
