"""Bo mạch MÔ PHỎNG dùng để kiểm thử hình học (Homography) và logic so khớp.

LƯU Ý: ảnh này không giống PCB thật, model YOLO sẽ không nhận diện được linh kiện vẽ giả.
Dùng cho: (1) đo sai số căn chỉnh khi biết đúng ma trận biến đổi, (2) kiểm thử logic lỗi
với detection mô phỏng. Hiệu năng detector trên ảnh thật phải đo bằng ảnh thật.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from src.reference.board import Component, ReferenceBoard, ID_PREFIX

# kích thước điển hình (w, h) theo loại, pixel trên ảnh chuẩn 1200x900
SIZES = {"Resistor": (46, 20), "Capacitor": (34, 22), "Inductor": (40, 40), "LED": (26, 18),
         "Diode": (40, 20), "Transistor": (34, 34), "IC": (110, 60), "Crystal / Oscillator": (50, 24),
         "Connector": (120, 40), "Button": (44, 44)}
TYPE_COLOR = {"Resistor": (60, 60, 200), "Capacitor": (40, 160, 220), "Inductor": (120, 90, 60),
              "LED": (50, 220, 50), "Diode": (30, 30, 30), "Transistor": (90, 90, 90),
              "IC": (25, 25, 25), "Crystal / Oscillator": (200, 200, 210),
              "Connector": (200, 200, 60), "Button": (180, 120, 30)}
TYPES = list(SIZES)


def make_reference(seed: int = 0, n_components: int = 32, size=(1200, 900), board_id="SYN_01"):
    """Trả về (ảnh chuẩn BGR, ReferenceBoard). Linh kiện được đặt không chồng lấn."""
    rng = np.random.default_rng(seed)
    W, H = size
    img = np.full((H, W, 3), (70, 120, 40), np.uint8)
    img = cv2.add(img, rng.integers(0, 14, img.shape, dtype=np.uint8))
    # đường mạch + pad + chữ silkscreen: tạo kết cấu cho việc khớp đặc trưng
    for _ in range(170):
        p = rng.integers(20, [W - 20, H - 20], 2)
        q = p + rng.integers(-130, 130, 2)
        cv2.line(img, tuple(map(int, p)), tuple(map(int, q)), (60, 175, 215), int(rng.integers(2, 5)), cv2.LINE_AA)
    for _ in range(260):
        c = rng.integers(10, [W - 10, H - 10], 2)
        cv2.circle(img, tuple(map(int, c)), int(rng.integers(4, 9)), (190, 200, 205), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(map(int, c)), 2, (30, 40, 30), -1)
    for k in range(70):
        t = "".join(rng.choice(list("ABCDEFGHJKLMNPRSTUVWXYZ0123456789"), int(rng.integers(2, 6))))
        o = rng.integers(20, [W - 90, H - 20], 2)
        cv2.putText(img, t, tuple(map(int, o)), cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 0.8)),
                    (240, 240, 240), 1, cv2.LINE_AA)
    cv2.rectangle(img, (8, 8), (W - 8, H - 8), (240, 240, 240), 3)
    for cx, cy in [(30, 30), (W - 30, 30), (30, H - 30), (W - 30, H - 30)]:   # lỗ bắt vít
        cv2.circle(img, (cx, cy), 14, (20, 20, 20), -1); cv2.circle(img, (cx, cy), 18, (200, 200, 200), 2)

    weights = np.array([8, 6, 2, 2, 2, 2, 3, 2, 1, 1], float)
    comps: list[Component] = []
    counters: dict[str, int] = {}
    tries = 0
    while len(comps) < n_components and tries < 5000:
        tries += 1
        t = str(rng.choice(TYPES, p=weights / weights.sum()))
        w, h = SIZES[t]
        if rng.random() < 0.5 and t in ("Resistor", "Diode", "Connector"):
            w, h = h, w
        x, y = rng.uniform(80 + w / 2, W - 80 - w / 2), rng.uniform(80 + h / 2, H - 80 - h / 2)
        if any(abs(x - c.x) < (w + c.w) / 2 + 22 and abs(y - c.y) < (h + c.h) / 2 + 22 for c in comps):
            continue
        pre = ID_PREFIX[t]; counters[pre] = counters.get(pre, 0) + 1
        comps.append(Component(f"{pre}{counters[pre]}", t, float(x), float(y), float(w), float(h)))
    for c in comps:
        p1 = (int(c.x - c.w / 2), int(c.y - c.h / 2)); p2 = (int(c.x + c.w / 2), int(c.y + c.h / 2))
        cv2.rectangle(img, p1, p2, TYPE_COLOR[c.type], -1)
        cv2.rectangle(img, p1, p2, (15, 15, 15), 1)
        cv2.putText(img, c.id, (p1[0], p1[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (250, 250, 250), 1, cv2.LINE_AA)
    return img, ReferenceBoard(board_id, (W, H), comps, image="reference.jpg")


def random_view_H(rng, ref_size, level: str = "medium", out_size=(1280, 960)):
    """Ma trận H_true: ảnh chuẩn -> ảnh chụp (xoay, nghiêng, co giãn, dịch). level: mild/medium/strong."""
    W, H = ref_size
    ow, oh = out_size
    rot = {"mild": 10, "medium": 25, "strong": 45}[level]
    jit = {"mild": 0.05, "medium": 0.11, "strong": 0.18}[level]
    sc = rng.uniform(0.7, 1.0)
    ang = math.radians(rng.uniform(-rot, rot))
    R = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float) - [W / 2, H / 2]
    dst = (corners @ R.T) * sc
    dst += rng.uniform(-jit, jit, (4, 2)) * [W, H] * sc          # nghiêng/phối cảnh
    dst += [ow / 2 + rng.uniform(-40, 40), oh / 2 + rng.uniform(-30, 30)]
    return cv2.getPerspectiveTransform(np.float32(corners + [W / 2, H / 2]), np.float32(dst))


def render_view(ref_img, H_true, out_size=(1280, 960), rng=None, photometric=True):
    """Chụp lại bo từ góc khác: warp + đổi sáng/tương phản + mờ nhẹ + nhiễu."""
    bg = np.full((out_size[1], out_size[0], 3), (110, 110, 105), np.uint8)
    warped = cv2.warpPerspective(ref_img, H_true, out_size, flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_TRANSPARENT, dst=bg)
    if photometric and rng is not None:
        a, b = rng.uniform(0.75, 1.25), rng.uniform(-25, 25)
        warped = cv2.convertScaleAbs(warped, alpha=a, beta=b)
        if rng.random() < 0.6:
            warped = cv2.GaussianBlur(warped, (0, 0), rng.uniform(0.5, 1.4))
        warped = cv2.add(warped, rng.integers(0, 10, warped.shape, dtype=np.uint8))
    return warped
