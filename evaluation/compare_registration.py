"""So sánh bộ căn chỉnh của nhóm (giai đoạn 2) với bộ SIFT đơn giản, trên bộ ảnh test của nhóm
(real_board/reference.jpg + make_test_cases). Sai số theo ground truth (px, hệ tọa độ ảnh chuẩn)."""
import sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cv2, numpy as np, pandas as pd
from evaluation.registration_eval_team import make_test_cases, ground_truth_error
from src.registration.homography import AdvancedRegistrar, Registrar

ref = cv2.imread(str(ROOT / "real_board/reference.jpg"))
cases = make_test_cases(ref, seed=0, n_random=8)
regs = {"team_advanced": AdvancedRegistrar(ref), "simple_sift": Registrar(ref, "sift")}
rows = []
for c in cases:
    row = {"test": c["name"]}
    for name, reg in regs.items():
        t0 = time.perf_counter(); r = reg.register(c["image"]); dt = time.perf_counter() - t0
        ok = r.H is not None and (r.ok or name == "team_advanced")
        row[f"{name}_ok"] = bool(r.ok)
        row[f"{name}_gt_rmse_px"] = ground_truth_error(r.H, c["G"], ref.shape, c["image"].shape)["rmse"] if ok else np.inf
        row[f"{name}_time_s"] = dt
    rows.append(row)
df = pd.DataFrame(rows).round(3)
df.to_csv(ROOT / "results/tables/registration_compare_team_vs_simple.csv", index=False)
print(df.to_string(index=False))
for n in regs:
    print(n, "pass<=3px:", int((df[f"{n}_gt_rmse_px"] <= 3).sum()), "/", len(df),
          "median", df[f"{n}_gt_rmse_px"].median().round(3), "mean time", df[f"{n}_time_s"].mean().round(2))
