"""Căn chỉnh ảnh kiểm tra về ảnh PCB chuẩn bằng đặc trưng cục bộ + RANSAC Homography.

H ánh xạ điểm (x, y) của ảnh KIỂM TRA sang hệ tọa độ ảnh CHUẨN:  x_ref ~ H @ x_test.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class RegistrationResult:
    H: np.ndarray | None
    ok: bool
    n_keypoints: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    reproj_rmse: float = float("nan")     # sai số tái chiếu trên inlier (pixel, hệ tọa độ chuẩn)
    method: str = ""
    message: str = ""

    def summary(self) -> dict:
        return {"ok": self.ok, "keypoints": self.n_keypoints, "matches": self.n_matches,
                "inliers": self.n_inliers, "inlier_ratio": round(self.inlier_ratio, 3),
                "reproj_rmse_px": None if np.isnan(self.reproj_rmse) else round(self.reproj_rmse, 2),
                "method": self.method, "message": self.message}


def warp_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H.astype(np.float64)).reshape(-1, 2)


def warp_image(img: np.ndarray, H: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(img, H, size, flags=cv2.INTER_LINEAR)


def _valid_homography(H: np.ndarray, src_size: tuple[int, int], dst_size: tuple[int, int]) -> bool:
    """Loại bỏ H suy biến: ảnh bốn góc phải còn là tứ giác lồi, diện tích hợp lý."""
    if H is None or not np.all(np.isfinite(H)):
        return False
    w, h = src_size
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float64)
    q = warp_points(H, corners)
    area = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    ratio = area / (dst_size[0] * dst_size[1])
    if not (0.05 < ratio < 20):
        return False
    # lồi: dấu tích có hướng của các cạnh liên tiếp phải đồng nhất
    s = []
    for i in range(4):
        a, b, c = q[i], q[(i + 1) % 4], q[(i + 2) % 4]
        s.append(np.sign((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])))
    return abs(sum(s)) == 4


class Registrar:
    """Đăng ký ảnh kiểm tra với ảnh chuẩn.

    method: "sift" (mặc định, bền với xoay/tỉ lệ/nghiêng) hoặc "orb" (nhanh hơn, kém bền hơn).
    """

    def __init__(self, ref_img: np.ndarray, method: str = "sift", max_side: int = 1600,
                 n_features: int = 5000, ratio: float = 0.75, ransac_thr: float = 4.0,
                 min_inliers: int = 15, min_inlier_ratio: float = 0.20):
        self.method = method.lower()
        self.max_side, self.ratio, self.ransac_thr = max_side, ratio, ransac_thr
        self.min_inliers, self.min_inlier_ratio = min_inliers, min_inlier_ratio
        self.ref_size = (ref_img.shape[1], ref_img.shape[0])
        if self.method == "sift":
            self.det = cv2.SIFT_create(nfeatures=n_features)
            self.norm = cv2.NORM_L2
        elif self.method == "orb":
            self.det = cv2.ORB_create(nfeatures=n_features, fastThreshold=10)
            self.norm = cv2.NORM_HAMMING
        else:
            raise ValueError("method phải là 'sift' hoặc 'orb'")
        self.ref_kp, self.ref_desc, self.ref_scale = self._features(ref_img)

    def _features(self, img: np.ndarray):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        s = min(1.0, self.max_side / max(g.shape[:2]))
        if s < 1.0:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)   # cân bằng sáng cục bộ
        kp, desc = self.det.detectAndCompute(g, None)
        return kp, desc, s

    def register(self, test_img: np.ndarray) -> RegistrationResult:
        kp, desc, s_t = self._features(test_img)
        res = RegistrationResult(None, False, n_keypoints=len(kp), method=self.method)
        if desc is None or self.ref_desc is None or len(kp) < 8:
            res.message = "Quá ít điểm đặc trưng trong ảnh kiểm tra"
            return res
        bf = cv2.BFMatcher(self.norm)
        knn = bf.knnMatch(desc, self.ref_desc, k=2)
        good = [m for m, *rest in knn if rest and m.distance < self.ratio * rest[0].distance]
        res.n_matches = len(good)
        if len(good) < 8:
            res.message = f"Chỉ {len(good)} cặp điểm khớp sau ratio-test"
            return res
        src = np.float32([kp[m.queryIdx].pt for m in good]) / s_t            # tọa độ ảnh test gốc
        dst = np.float32([self.ref_kp[m.trainIdx].pt for m in good]) / self.ref_scale
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_thr, maxIters=5000, confidence=0.999)
        if H is None:
            res.message = "RANSAC không tìm được Homography"
            return res
        inl = mask.ravel().astype(bool)
        res.n_inliers = int(inl.sum())
        res.inlier_ratio = res.n_inliers / len(good)
        proj = warp_points(H, src[inl])
        res.reproj_rmse = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, axis=1))))
        res.H = H
        test_size = (test_img.shape[1], test_img.shape[0])
        if res.n_inliers < self.min_inliers or res.inlier_ratio < self.min_inlier_ratio:
            res.message = f"Căn chỉnh kém tin cậy (inliers={res.n_inliers}, tỉ lệ={res.inlier_ratio:.2f})"
            return res
        if not _valid_homography(H, test_size, self.ref_size):
            res.message = "Homography suy biến (méo bất thường)"
            return res
        res.ok = True
        res.message = "OK"
        return res


def register_from_points(test_pts, ref_pts) -> np.ndarray:
    """Phương án dự phòng thủ công: >=4 điểm tương ứng (ví dụ bốn góc bo click tay)."""
    H, _ = cv2.findHomography(np.float32(test_pts), np.float32(ref_pts), 0)
    return H


def scale_only_transform(test_size: tuple[int, int], ref_size: tuple[int, int]) -> np.ndarray:
    """Mốc so sánh 'không căn chỉnh': chỉ co giãn ảnh kiểm tra cho bằng kích thước ảnh chuẩn."""
    return np.diag([ref_size[0] / test_size[0], ref_size[1] / test_size[1], 1.0])


class AdvancedRegistrar:
    """Bộ căn chỉnh của nhóm (src/registration/pcb_registration.py) bọc về cùng giao diện với Registrar.

    Mạnh hơn: SIFT->AKAZE->ORB dự phòng, thử ảnh lật gương, tinh chỉnh lặp + ECC (sub-pixel), kiểm tra NCC.
    Chậm hơn (~2.5 s/ảnh 2000x1333 so với ~0.6 s)."""

    def __init__(self, ref_img: np.ndarray, **kw):
        from src.registration.pcb_registration import PCBRegistration
        self.impl = PCBRegistration(ref_img, **kw)
        self.ref_size = (ref_img.shape[1], ref_img.shape[0])
        self.method = "advanced"

    def register(self, test_img: np.ndarray) -> RegistrationResult:
        r = self.impl.register(test_img)
        ok = r.status == "OK" and r.H is not None
        msg = "OK" if ok else ("; ".join(r.reasons) or r.status)
        return RegistrationResult(
            H=r.H if r.success else None, ok=ok, n_matches=r.total_matches, n_inliers=r.total_inliers,
            inlier_ratio=r.inlier_ratio / 100.0, reproj_rmse=r.rmse, method=f"advanced/{r.method}/{r.variant}",
            message=msg)
