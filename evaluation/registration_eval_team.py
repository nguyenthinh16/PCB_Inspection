"""
registration_eval.py - Sinh bộ ảnh kiểm thử nhiều góc chụp và đánh giá sai số
căn chỉnh bằng GROUND TRUTH (biết chính xác phép biến đổi đã áp dụng).

test = warp(reference, G)  =>  H_ước_lượng @ G phải xấp xỉ ma trận đơn vị.
Sai số GT = khoảng cách giữa p và H(G(p)) trên lưới điểm của ảnh Reference.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

BG = (114, 114, 114)   # nền xám giống mặt bàn chụp


# ----------------------------------------------------------------------
# Ma trận biến đổi
# ----------------------------------------------------------------------
def similarity(ref_w, ref_h, out_w, out_h, angle=0.0, scale=1.0,
               tx=0.0, ty=0.0, fit=True, flip=False) -> np.ndarray:
    """G = T(tâm_out + t) @ R @ S @ Flip @ T(-tâm_ref). 'fit' co ảnh để không bị cắt khi xoay."""
    a = np.deg2rad(angle)
    c, s = np.cos(a), np.sin(a)
    if fit:
        f = min(out_w / (ref_w * abs(c) + ref_h * abs(s)),
                out_h / (ref_w * abs(s) + ref_h * abs(c)))
        scale = min(1.0, f) * scale
    T0 = np.array([[1, 0, -ref_w / 2], [0, 1, -ref_h / 2], [0, 0, 1]], float)
    F = np.diag([-1.0 if flip else 1.0, 1, 1])
    S = np.diag([scale, scale, 1.0])
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
    T1 = np.array([[1, 0, out_w / 2 + tx], [0, 1, out_h / 2 + ty], [0, 0, 1]], float)
    return T1 @ R @ S @ F @ T0


def tilt(out_w, out_h, strength, rng) -> np.ndarray:
    """Ma trận phối cảnh: dịch ngẫu nhiên 4 góc tối đa strength * kích thước."""
    src = np.float32([[0, 0], [out_w, 0], [out_w, out_h], [0, out_h]])
    jitter = rng.uniform(-strength, strength, (4, 2)) * [out_w, out_h]
    dst = (src + jitter).astype(np.float32)
    return cv2.getPerspectiveTransform(src, dst).astype(np.float64)


def photometric(img, rng, brightness=0, contrast=1.0, noise=0.0,
                blur=0.0, jpeg=0) -> np.ndarray:
    out = img.astype(np.float32) * contrast + brightness
    if noise > 0:
        out += rng.normal(0, noise, out.shape)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    if jpeg > 0:
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        out = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED)
    return out


def render(ref, G, size) -> np.ndarray:
    return cv2.warpPerspective(ref, G, size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=BG)


# ----------------------------------------------------------------------
# Bộ ảnh kiểm thử
# ----------------------------------------------------------------------
def make_test_cases(reference: np.ndarray, seed: int = 0, n_random: int = 8,
                    include_photometric: bool = True) -> List[Dict]:
    """Trả về list dict(name, image, G). Bao phủ xoay / nghiêng / lệch / tỉ lệ /
    lật gương / ánh sáng / nhiễu / mờ / tổ hợp ngẫu nhiên."""
    rng = np.random.default_rng(seed)
    h, w = reference.shape[:2]
    sim = lambda **k: similarity(w, h, w, h, **k)
    cases = []

    def add(name, G, post=None, size=(w, h)):
        img = render(reference, G, size)
        if post:
            img = photometric(img, rng, **post)
        cases.append(dict(name=name, image=img, G=G))

    add("rotation_15", sim(angle=15))
    add("rotation_-37", sim(angle=-37))
    add("rotation_90", sim(angle=90))
    add("rotation_180", sim(angle=180))
    add("translation", sim(tx=80, ty=50, scale=0.85))
    add("scale_0.6", sim(scale=0.6))
    add("scale_1.4", sim(scale=1.4))
    add("tilt_mild", tilt(w, h, 0.06, rng) @ sim(scale=0.85))
    add("tilt_strong", tilt(w, h, 0.14, rng) @ sim(scale=0.8))
    add("combined", tilt(w, h, 0.08, rng) @ sim(angle=12, scale=0.9, tx=30, ty=20))
    add("mirror", sim(flip=True))
    add("mirror_rot_30", sim(flip=True, angle=30))

    if include_photometric:
        add("dark_lowcontrast", sim(angle=8, scale=0.9),
            post=dict(brightness=-60, contrast=0.6, noise=6))
        add("bright_overexposed", sim(angle=-10, scale=0.9),
            post=dict(brightness=50, contrast=1.3))
        add("noisy_blur_jpeg", tilt(w, h, 0.07, rng) @ sim(scale=0.85),
            post=dict(noise=12, blur=1.6, jpeg=35))

    for k in range(n_random):
        G = (tilt(w, h, rng.uniform(0.02, 0.12), rng)
             @ sim(angle=rng.uniform(-180, 180), scale=rng.uniform(0.55, 1.2),
                   tx=rng.uniform(-60, 60), ty=rng.uniform(-60, 60),
                   flip=bool(rng.random() < 0.2)))
        add(f"random_{k:02d}", G,
            post=dict(brightness=rng.uniform(-30, 30), contrast=rng.uniform(0.7, 1.3),
                      noise=rng.uniform(0, 8), blur=rng.uniform(0, 1.2)))
    return cases


# ----------------------------------------------------------------------
# Sai số theo ground truth
# ----------------------------------------------------------------------
def ground_truth_error(H, G, ref_shape, test_shape, grid=9, margin=0.08) -> Dict:
    """Sai số (pixel, hệ tọa độ Reference) trên lưới điểm nằm trong ảnh test."""
    h, w = ref_shape[:2]
    th, tw = test_shape[:2]
    xs = np.linspace(margin * w, (1 - margin) * w, grid)
    ys = np.linspace(margin * h, (1 - margin) * h, grid)
    pts = np.array([[x, y] for y in ys for x in xs], np.float64)
    pt = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), G).reshape(-1, 2)
    inside = (pt[:, 0] >= 0) & (pt[:, 0] <= tw - 1) & (pt[:, 1] >= 0) & (pt[:, 1] <= th - 1)
    if inside.sum() < 4:
        return dict(rmse=np.inf, mean=np.inf, max=np.inf, n=int(inside.sum()))
    back = cv2.perspectiveTransform(pt[inside].reshape(-1, 1, 2), H).reshape(-1, 2)
    err = np.linalg.norm(back - pts[inside], axis=1)
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mean=float(err.mean()),
                max=float(err.max()), n=int(inside.sum()))


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------
def benchmark(registrar, cases: List[Dict], out_dirs: Optional[Dict[str, Path]] = None,
              pass_rmse: float = 3.0) -> pd.DataFrame:
    """Chạy toàn bộ case, trả về DataFrame. out_dirs: before/after/matches/overlay."""
    rows = []
    for c in cases:
        t0 = time.perf_counter()
        res = registrar.register(c["image"])
        dt = time.perf_counter() - t0
        row = {"Test": c["name"], "Status": res.status, "Method": res.method,
               "Variant": res.variant, "Time (s)": round(dt, 2)}
        if res.success:
            gt = ground_truth_error(res.H, c["G"], registrar.reference.shape,
                                    c["image"].shape)
            row.update({
                "Matches": res.total_matches, "Inliers": res.total_inliers,
                "Inlier Ratio (%)": round(res.inlier_ratio, 2),
                "RMSE inlier (px)": round(res.rmse, 3),
                "Holdout RMSE (px)": round(res.rmse_holdout, 3),
                "GT RMSE (px)": round(gt["rmse"], 3),
                "GT Max (px)": round(gt["max"], 3),
                "NCC": round(res.ncc, 4),
                "Pass": bool(gt["rmse"] <= pass_rmse),
            })
            if out_dirs:
                n = c["name"]
                cv2.imwrite(str(out_dirs["before"] / f"{n}.jpg"), c["image"])
                cv2.imwrite(str(out_dirs["after"] / f"{n}.jpg"), res.aligned)
                cv2.imwrite(str(out_dirs["matches"] / f"{n}_matches.jpg"),
                            registrar.draw_matches(res))
                cv2.imwrite(str(out_dirs["overlay"] / f"{n}_overlay.jpg"),
                            registrar.make_overlay(res.aligned))
        else:
            row["Pass"] = False
            row["Reasons"] = "; ".join(res.reasons)
        rows.append(row)
    return pd.DataFrame(rows)
