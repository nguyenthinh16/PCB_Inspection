"""
[Mã của nhóm - giai đoạn 2, giữ nguyên nội dung gốc]
registration.py - Căn chỉnh ảnh PCB về hệ tọa độ PCB chuẩn (Reference).

Pipeline:
    tiền xử lý (CLAHE, thu nhỏ)  ->  SIFT/AKAZE/ORB  ->  match + Lowe ratio
    ->  MAGSAC/RANSAC Homography  ->  kiểm tra H hợp lệ  ->  tinh chỉnh lặp
    ->  ECC (sub-pixel)  ->  đánh giá (RMSE, hold-out RMSE, NCC, coverage)

Điểm mạnh so với bản cũ:
  * Nhiều bộ phát hiện đặc trưng, tự chuyển sang bộ khác khi bộ đầu thất bại.
  * Chịu được xoay mọi góc, nghiêng, lệch, đổi tỉ lệ, ảnh lật gương,
    thay đổi sáng / nhiễu / mờ (RootSIFT + CLAHE).
  * Kiểm tra H (định thức, lồi, tỉ lệ diện tích, độ méo) để loại nghiệm sai.
  * Tinh chỉnh lặp + ECC để giảm sai số về mức sub-pixel.
  * Không ném exception khi thất bại: trả về status FAILED / LOW_CONFIDENCE.
  * Ảnh lớn được thu nhỏ khi dò đặc trưng, nhưng H luôn ở tọa độ ảnh gốc.

Quy ước: H biến đổi tọa độ ảnh test -> tọa độ ảnh Reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np

__all__ = ["PCBRegistration", "RegistrationResult"]


# ----------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------
def _to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    out = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX)
    return out.astype(np.uint8)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def _reproj_err(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    proj = cv2.perspectiveTransform(
        src.reshape(-1, 1, 2).astype(np.float64), H.astype(np.float64)
    ).reshape(-1, 2)
    return np.linalg.norm(proj - dst, axis=1)


@dataclass
class _RefFeatures:
    kps: list
    desc: np.ndarray
    pts: np.ndarray          # tọa độ ở độ phân giải gốc
    gray: np.ndarray         # ảnh xám đã thu nhỏ + CLAHE (để vẽ)
    scale: float


@dataclass
class RegistrationResult:
    status: str                              # OK | LOW_CONFIDENCE | FAILED
    H: Optional[np.ndarray] = None           # test -> reference
    aligned: Optional[np.ndarray] = None
    valid_mask: Optional[np.ndarray] = None  # vùng ảnh aligned có dữ liệu thật
    method: str = ""
    variant: str = ""                        # normal | mirror
    total_matches: int = 0
    total_inliers: int = 0
    inlier_ratio: float = 0.0                # %
    rmse: float = float("inf")               # trên inliers, theo H cuối cùng
    median_error: float = float("inf")
    rmse_holdout: float = float("inf")       # sai số trên điểm KHÔNG dùng để fit
    ncc: float = -1.0                        # tương quan ảnh aligned vs reference
    coverage: float = 0.0                    # % diện tích reference được phủ
    reasons: List[str] = field(default_factory=list)
    _vis: Dict = field(default_factory=dict, repr=False)

    @property
    def success(self) -> bool:
        return self.status in ("OK", "LOW_CONFIDENCE")

    # tương thích code notebook cũ: result["aligned"], result["rmse"] ...
    _ALIAS = {
        "aligned": "aligned", "H": "H", "total_matches": "total_matches",
        "total_inliers": "total_inliers", "inlier_ratio": "inlier_ratio",
        "rmse": "rmse", "keypoints": "_kps", "matches": "_matches",
        "inlier_mask": "_inl",
    }

    def __getitem__(self, key):
        if key in ("keypoints", "matches", "inlier_mask"):
            return self._vis[{"keypoints": "kps", "matches": "matches",
                              "inlier_mask": "inl"}[key]]
        return getattr(self, self._ALIAS[key])

    def summary(self) -> dict:
        return {
            "Status": self.status, "Method": self.method,
            "Variant": self.variant, "Matches": self.total_matches,
            "Inliers": self.total_inliers,
            "Inlier Ratio (%)": round(self.inlier_ratio, 2),
            "RMSE (px)": round(self.rmse, 3),
            "Median err (px)": round(self.median_error, 3),
            "Holdout RMSE (px)": round(self.rmse_holdout, 3),
            "NCC": round(self.ncc, 4), "Coverage (%)": round(self.coverage, 1),
        }


# ----------------------------------------------------------------------
# Module chính
# ----------------------------------------------------------------------
class PCBRegistration:
    def __init__(
        self,
        reference_image: np.ndarray,
        methods: Sequence[str] = ("sift", "akaze", "orb"),
        max_dim: int = 2000,
        nfeatures: int = 8000,
        ratio_threshold: float = 0.75,
        ratio_relaxed: float = 0.85,
        ransac_threshold: float = 3.0,
        min_inliers: int = 15,
        min_inlier_ratio: float = 0.20,
        min_ncc: float = 0.30,
        try_mirror: bool = True,
        refine_iters: int = 2,
        ecc_refine: bool = True,
        use_clahe: bool = True,
        interpolation: int = cv2.INTER_LINEAR,
    ):
        if reference_image is None or reference_image.size == 0:
            raise ValueError("Ảnh Reference rỗng.")
        for m in methods:
            if m not in ("sift", "akaze", "orb"):
                raise ValueError(f"Phương pháp không hỗ trợ: {m}")

        self.reference = _to_uint8(reference_image)
        self.ref_h, self.ref_w = self.reference.shape[:2]
        self.methods = tuple(methods)
        self.max_dim = max_dim
        self.nfeatures = nfeatures
        self.ratio = ratio_threshold
        self.ratio_relaxed = ratio_relaxed
        self.ransac_threshold = ransac_threshold
        self.min_inliers = min_inliers
        self.min_inlier_ratio = min_inlier_ratio
        self.min_ncc = min_ncc
        self.try_mirror = try_mirror
        self.refine_iters = refine_iters
        self.ecc_refine = ecc_refine
        self.use_clahe = use_clahe
        self.interpolation = interpolation

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._detectors: Dict[str, object] = {}
        self._ref_cache: Dict[str, Optional[_RefFeatures]] = {}
        self._ref_gray_full = _to_gray(self.reference)

        # ảnh reference dùng để tính NCC (nhỏ, làm mờ nhẹ)
        s = min(1.0, 512.0 / max(self.ref_w, self.ref_h))
        self._eval_size = (max(8, int(self.ref_w * s)), max(8, int(self.ref_h * s)))
        self._ref_eval = self._eval_gray(self._ref_gray_full)

        # chỉ giữ các bộ dò khả dụng và tìm được đặc trưng trên Reference
        self.methods = tuple(m for m in self.methods if self._get_ref(m) is not None)
        if not self.methods:
            raise ValueError("Không tìm thấy đặc trưng trong ảnh Reference.")

    # tương thích code cũ
    @property
    def ref_keypoints(self):
        return self._get_ref(self.methods[0]).kps

    @property
    def ref_descriptors(self):
        return self._get_ref(self.methods[0]).desc

    # ------------------------------------------------------------------
    # Đặc trưng
    # ------------------------------------------------------------------
    def _get_detector(self, method: str):
        if method not in self._detectors:
            if method == "sift":
                det = cv2.SIFT_create(nfeatures=self.nfeatures,
                                      contrastThreshold=0.02, edgeThreshold=15)
            elif method == "akaze":
                fn = getattr(cv2, "AKAZE_create", None) or getattr(cv2.features2d, "AKAZE_create", None) \
                    if hasattr(cv2, "features2d") else getattr(cv2, "AKAZE_create", None)
                if fn is None:
                    raise AttributeError("AKAZE không có trong bản OpenCV này")
                det = fn(threshold=5e-4)
            else:
                det = cv2.ORB_create(nfeatures=self.nfeatures, scaleFactor=1.2,
                                     nlevels=12, edgeThreshold=15,
                                     fastThreshold=10)
            self._detectors[method] = det
        return self._detectors[method]

    def _preprocess(self, image: np.ndarray):
        gray = _to_gray(_to_uint8(image))
        scale = min(1.0, self.max_dim / float(max(gray.shape[:2])))
        if scale < 1.0:
            gray = cv2.resize(gray, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_AREA)
        if self.use_clahe:
            gray = self._clahe.apply(gray)
        return gray, scale

    def _detect(self, gray: np.ndarray, method: str):
        try:
            detector = self._get_detector(method)
        except (AttributeError, cv2.error):
            return None                      # bộ dò không khả dụng -> bỏ qua
        kps, desc = detector.detectAndCompute(gray, None)
        if desc is None or len(kps) < 8:
            return None
        if method == "sift":                      # RootSIFT: match ổn định hơn
            desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
            desc = np.sqrt(desc).astype(np.float32)
        return kps, desc

    def _get_ref(self, method: str) -> Optional[_RefFeatures]:
        if method not in self._ref_cache:
            gray, s = self._preprocess(self.reference)
            det = self._detect(gray, method)
            if det is None:
                self._ref_cache[method] = None
            else:
                kps, desc = det
                pts = np.float32([k.pt for k in kps]) / s
                self._ref_cache[method] = _RefFeatures(kps, desc, pts, gray, s)
        return self._ref_cache[method]

    def _match(self, desc_t, desc_r, method: str, ratio: float):
        if len(desc_t) < 2 or len(desc_r) < 2:
            return []
        if method == "sift":
            matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5),
                                            dict(checks=64))
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        best: Dict[int, cv2.DMatch] = {}
        for pair in matcher.knnMatch(desc_t, desc_r, k=2):
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < ratio * n.distance:
                # mỗi điểm reference chỉ giữ match tốt nhất (loại match trùng)
                if m.trainIdx not in best or m.distance < best[m.trainIdx].distance:
                    best[m.trainIdx] = m
        return list(best.values())

    # ------------------------------------------------------------------
    # Homography
    # ------------------------------------------------------------------
    def _estimate(self, src: np.ndarray, dst: np.ndarray, thr: float):
        if len(src) < 4:
            return None
        H = mask = None
        if hasattr(cv2, "USAC_MAGSAC"):
            try:
                H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, thr,
                                             maxIters=10000, confidence=0.9999)
            except cv2.error:
                H = None
        if H is None:
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thr,
                                         maxIters=10000, confidence=0.9999)
        if H is None or mask is None or abs(H[2, 2]) < 1e-12:
            return None
        inl = mask.ravel().astype(bool)
        # fit lại bằng bình phương tối thiểu trên inliers
        if inl.sum() >= 8:
            H2, _ = cv2.findHomography(src[inl], dst[inl], 0)
            if H2 is not None and np.all(np.isfinite(H2)):
                inl2 = _reproj_err(H2, src, dst) < thr
                if inl2.sum() >= inl.sum():
                    H, inl = H2, inl2
        return H / H[2, 2], inl

    def _valid_H(self, H: np.ndarray, w: int, h: int, max_aniso: float = 8.0):
        if H is None or not np.all(np.isfinite(H)):
            return False, "H không hữu hạn"
        if np.linalg.det(H[:2, :2]) <= 0:
            return False, "H suy biến / đảo hướng"
        s = np.linalg.svd(H[:2, :2], compute_uv=False)
        if s[-1] < 1e-6 or s[0] / s[-1] > max_aniso:
            return False, "H méo quá mức"
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        q = cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                     H.astype(np.float64)).reshape(-1, 2)
        if not np.all(np.isfinite(q)):
            return False, "góc ảnh không hữu hạn"
        q32 = q.astype(np.float32).reshape(-1, 1, 2)
        if not cv2.isContourConvex(q32):
            return False, "tứ giác sau biến đổi không lồi"
        ratio = cv2.contourArea(q32) / float(self.ref_w * self.ref_h)
        if not (0.02 <= ratio <= 100):
            return False, f"tỉ lệ diện tích bất thường ({ratio:.3f})"
        return True, ""

    def _small_correction(self, Hr: np.ndarray, frac: float = 0.08) -> bool:
        c = np.float32([[0, 0], [self.ref_w, 0], [self.ref_w, self.ref_h],
                        [0, self.ref_h]])
        q = cv2.perspectiveTransform(c.reshape(-1, 1, 2),
                                     Hr.astype(np.float64)).reshape(-1, 2)
        diag = float(np.hypot(self.ref_w, self.ref_h))
        return bool(np.all(np.isfinite(q)) and np.abs(q - c).max() < frac * diag)

    # ------------------------------------------------------------------
    # Một lần thử căn chỉnh với 1 phương pháp
    # ------------------------------------------------------------------
    def _attempt(self, image, method, thr, ratios):
        ref = self._get_ref(method)
        if ref is None:
            return None
        gray, s_t = self._preprocess(image)
        det = self._detect(gray, method)
        if det is None:
            return None
        kps, desc = det
        pts_all = np.float32([k.pt for k in kps]) / s_t
        h, w = image.shape[:2]

        best = None
        for r in ratios:
            matches = self._match(desc, ref.desc, method, r)
            if len(matches) < 4:
                continue
            q = np.fromiter((m.queryIdx for m in matches), dtype=int)
            t = np.fromiter((m.trainIdx for m in matches), dtype=int)
            tp, rp = pts_all[q], ref.pts[t]
            est = self._estimate(tp, rp, thr)
            if est is None:
                continue
            H, inl = est
            ok, _ = self._valid_H(H, w, h)
            if not ok:
                continue
            cand = dict(method=method, H=H, tp=tp, rp=rp, inl=inl,
                        matches=matches, kps=kps, gray=gray, ref=ref,
                        n_total=len(matches), n_inl=int(inl.sum()))
            if best is None or cand["n_inl"] > best["n_inl"]:
                best = cand
            if cand["n_inl"] >= 2 * self.min_inliers and inl.mean() >= 0.3:
                break
        return best

    def _is_good(self, cand) -> bool:
        return (cand is not None
                and cand["n_inl"] >= 2 * self.min_inliers
                and cand["n_inl"] / cand["n_total"] >= 0.3)

    # ------------------------------------------------------------------
    # Warp + đánh giá
    # ------------------------------------------------------------------
    def _warp(self, image, H):
        h, w = image.shape[:2]
        size = (self.ref_w, self.ref_h)
        aligned = cv2.warpPerspective(image, H, size, flags=self.interpolation,
                                      borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0)
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, size,
                                   flags=cv2.INTER_NEAREST,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return aligned, mask

    def _eval_gray(self, gray):
        g = cv2.resize(gray, self._eval_size, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(g, (0, 0), 1.5).astype(np.float32)

    def _ncc(self, aligned, mask) -> float:
        g = self._eval_gray(_to_gray(_to_uint8(aligned)))
        m = cv2.resize(mask, self._eval_size, interpolation=cv2.INTER_NEAREST)
        m = cv2.erode(m, np.ones((7, 7), np.uint8)) > 0
        if m.sum() < 500:
            return -1.0
        a = self._ref_eval[m] - self._ref_eval[m].mean()
        b = g[m] - g[m].mean()
        den = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / den) if den > 1e-9 else -1.0

    def _ecc(self, test_image, H):
        """Tinh chỉnh sub-pixel bằng ECC (homography). Trả về H mới hoặc None."""
        aligned, mask = self._warp(test_image, H)
        e = min(1.0, 1000.0 / max(self.ref_w, self.ref_h))
        size = (max(8, int(self.ref_w * e)), max(8, int(self.ref_h * e)))
        ref_s = cv2.GaussianBlur(cv2.resize(self._ref_gray_full, size,
                                            interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        al_s = cv2.GaussianBlur(cv2.resize(_to_gray(_to_uint8(aligned)), size,
                                           interpolation=cv2.INTER_AREA), (0, 0), 1.0)
        m = cv2.erode(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST),
                      np.ones((9, 9), np.uint8))
        W = np.eye(3, dtype=np.float32)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-6)
        try:
            cv2.findTransformECC(ref_s, al_s, W, cv2.MOTION_HOMOGRAPHY, crit, m, 5)
        except cv2.error:
            return None
        S = np.diag([e, e, 1.0])
        Hr = np.linalg.inv(S) @ np.linalg.inv(W.astype(np.float64)) @ S
        if not self._small_correction(Hr, 0.03):
            return None
        Hn = Hr @ H
        return Hn / Hn[2, 2]

    @staticmethod
    def _holdout_rmse(tp, rp, inl) -> float:
        idx = np.flatnonzero(inl)
        if len(idx) < 16:
            return float("inf")
        np.random.default_rng(0).shuffle(idx)
        a, b = idx[: len(idx) // 2], idx[len(idx) // 2:]
        Hh, _ = cv2.findHomography(tp[a], rp[a], 0)
        if Hh is None:
            return float("inf")
        err = _reproj_err(Hh, tp[b], rp[b])
        return float(np.sqrt(np.mean(err ** 2)))

    # ------------------------------------------------------------------
    # Hàm chính
    # ------------------------------------------------------------------
    def register(self, test_image: np.ndarray) -> RegistrationResult:
        if test_image is None or test_image.size == 0:
            return RegistrationResult(status="FAILED", reasons=["ảnh test rỗng"])
        test_image = _to_uint8(test_image)
        h_t, w_t = test_image.shape[:2]
        thr = self.ransac_threshold
        ratios = (self.ratio, self.ratio_relaxed)
        eye = np.eye(3)
        flip = np.array([[-1, 0, w_t - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64)

        best, best_variant, best_F = None, "normal", eye

        def search(image, variant, F):
            nonlocal best, best_variant, best_F
            for method in self.methods:
                cand = self._attempt(image, method, thr, ratios)
                if cand is None:
                    continue
                if best is None or cand["n_inl"] > best["n_inl"]:
                    best, best_variant, best_F = cand, variant, F
                if self._is_good(cand):
                    return True
            return False

        found = search(test_image, "normal", eye)
        if not found and self.try_mirror:
            search(cv2.flip(test_image, 1), "mirror", flip)

        if best is None:
            return RegistrationResult(
                status="FAILED",
                reasons=["không tìm được Homography hợp lệ "
                         "(ảnh quá mờ / thiếu đặc trưng / không phải cùng PCB)"])

        method = best["method"]
        H = best["H"] @ best_F
        H /= H[2, 2]

        # điểm test ở tọa độ ảnh gốc (đảo lại nếu là ảnh lật)
        tp, rp = best["tp"].copy(), best["rp"]
        if best_variant == "mirror":
            tp[:, 0] = (w_t - 1) - tp[:, 0]

        aligned, mask = self._warp(test_image, H)
        ncc = self._ncc(aligned, mask)

        # --- tinh chỉnh lặp bằng đặc trưng ---
        for _ in range(self.refine_iters):
            cand = self._attempt(aligned, method, max(1.0, thr * 0.5), (self.ratio,))
            if cand is None or cand["n_inl"] < self.min_inliers:
                break
            if not self._small_correction(cand["H"]):
                break
            Hn = cand["H"] @ H
            Hn /= Hn[2, 2]
            al2, m2 = self._warp(test_image, Hn)
            ncc2 = self._ncc(al2, m2)
            if ncc2 > ncc:
                H, aligned, mask, ncc = Hn, al2, m2, ncc2
            else:
                break

        # --- tinh chỉnh sub-pixel bằng ECC ---
        if self.ecc_refine:
            Hn = self._ecc(test_image, H)
            if Hn is not None:
                al2, m2 = self._warp(test_image, Hn)
                ncc2 = self._ncc(al2, m2)
                if ncc2 > ncc:
                    H, aligned, mask, ncc = Hn, al2, m2, ncc2

        # --- số liệu cuối cùng theo H cuối ---
        err = _reproj_err(H, tp, rp)
        inl = err < thr
        n_total = len(err)
        n_inl = int(inl.sum())
        rmse = float(np.sqrt(np.mean(err[inl] ** 2))) if n_inl else float("inf")
        med = float(np.median(err[inl])) if n_inl else float("inf")
        ratio_pct = 100.0 * n_inl / n_total if n_total else 0.0
        coverage = 100.0 * float((mask > 0).mean())
        holdout = self._holdout_rmse(tp, rp, best["inl"])

        reasons = []
        if n_inl < self.min_inliers:
            reasons.append(f"ít inliers ({n_inl} < {self.min_inliers})")
        if ratio_pct < 100 * self.min_inlier_ratio:
            reasons.append(f"inlier ratio thấp ({ratio_pct:.1f}%)")
        if ncc < self.min_ncc:
            reasons.append(f"NCC thấp ({ncc:.2f})")
        if coverage < 30:
            reasons.append(f"ảnh chỉ phủ {coverage:.0f}% PCB chuẩn")

        vis = dict(kps=best["kps"], matches=best["matches"], inl=best["inl"],
                   test_gray=best["gray"], ref=best["ref"])
        return RegistrationResult(
            status="OK" if not reasons else "LOW_CONFIDENCE",
            H=H, aligned=aligned, valid_mask=mask, method=method,
            variant=best_variant, total_matches=n_total, total_inliers=n_inl,
            inlier_ratio=ratio_pct, rmse=rmse, median_error=med,
            rmse_holdout=holdout, ncc=ncc, coverage=coverage,
            reasons=reasons, _vis=vis)

    # ------------------------------------------------------------------
    # Chuẩn hóa tọa độ detection
    # ------------------------------------------------------------------
    @staticmethod
    def _get_H(H) -> np.ndarray:
        if isinstance(H, RegistrationResult):
            H = H.H
        if H is None:
            raise ValueError("Không có Homography (căn chỉnh thất bại).")
        return np.asarray(H, dtype=np.float64).reshape(3, 3)

    def transform_points(self, points, H) -> np.ndarray:
        """Tọa độ trên ảnh test -> tọa độ trên PCB chuẩn."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self._get_H(H)).reshape(-1, 2)

    def transform_point(self, point, H) -> np.ndarray:
        return self.transform_points([point], H)[0]

    def inverse_transform_points(self, points, H) -> np.ndarray:
        """Tọa độ trên PCB chuẩn -> tọa độ trên ảnh test."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(
            pts, np.linalg.inv(self._get_H(H))).reshape(-1, 2)

    def transform_boxes(self, boxes, H) -> np.ndarray:
        """Bounding box (x1,y1,x2,y2) trên ảnh test -> box bao trên PCB chuẩn."""
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        corners = np.stack([b[:, [0, 1]], b[:, [2, 1]],
                            b[:, [2, 3]], b[:, [0, 3]]], axis=1).reshape(-1, 2)
        t = self.transform_points(corners, H).reshape(-1, 4, 2)
        return np.concatenate([t.min(axis=1), t.max(axis=1)], axis=1)

    def normalize_points(self, points_ref) -> np.ndarray:
        """Tọa độ pixel trên PCB chuẩn -> [0,1] (độc lập độ phân giải)."""
        p = np.asarray(points_ref, dtype=np.float64).reshape(-1, 2)
        return p / np.array([self.ref_w, self.ref_h])

    # ------------------------------------------------------------------
    # Trực quan hóa
    # ------------------------------------------------------------------
    def draw_matches(self, result: RegistrationResult, max_draw: int = 300):
        v = result._vis
        if not v:
            raise ValueError("Kết quả không có dữ liệu matches.")
        inl = v["inl"]
        idx = np.flatnonzero(inl)[:max_draw]
        sel = [v["matches"][i] for i in idx]
        ref = v["ref"]
        return cv2.drawMatches(v["test_gray"], v["kps"], ref.gray, ref.kps, sel,
                               None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    def make_overlay(self, aligned: np.ndarray) -> np.ndarray:
        """Reference = kênh đỏ, aligned = xanh lục/lam. Trùng khớp -> xám."""
        a = _to_gray(_to_uint8(aligned))
        r = self._ref_gray_full
        return cv2.merge([a, a, r])          # BGR: B=a, G=a, R=ref

    def make_checkerboard(self, aligned: np.ndarray, tiles: int = 8) -> np.ndarray:
        ref = self.reference if self.reference.ndim == 3 else \
            cv2.cvtColor(self.reference, cv2.COLOR_GRAY2BGR)
        al = aligned if aligned.ndim == 3 else cv2.cvtColor(aligned, cv2.COLOR_GRAY2BGR)
        ys, xs = np.mgrid[0:self.ref_h, 0:self.ref_w]
        sel = ((ys * tiles // self.ref_h) + (xs * tiles // self.ref_w)) % 2 == 0
        out = ref.copy()
        out[sel] = al[sel]
        return out
