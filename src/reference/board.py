"""Cấu hình PCB chuẩn (reference board): danh sách vị trí linh kiện trong hệ tọa độ ảnh chuẩn."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[2]


def load_class_names(path: str | Path | None = None) -> list[str]:
    path = Path(path) if path else ROOT / "configs" / "classes.txt"
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# Tiền tố mã vị trí khi tự sinh ID (R1, C1, U1...)
ID_PREFIX = {
    "Resistor": "R", "Capacitor": "C", "Inductor": "L", "Crystal / Oscillator": "Y",
    "LED": "LED", "Diode": "D", "Transistor": "Q", "IC": "U", "Regulator": "VR",
    "Fuse": "F", "Button": "BTN", "Switch": "SW", "Relay": "K", "Buzzer": "BZ",
    "Potentiometer": "RV", "Pin Header": "JP", "Connector": "J", "Transformer": "T",
    "Battery": "BT",
}


@dataclass
class Component:
    id: str
    type: str
    x: float          # tâm, hệ tọa độ ảnh chuẩn (pixel)
    y: float
    w: float
    h: float
    tol_px: Optional[float] = None    # dung sai vị trí riêng (nếu None dùng mặc định theo kích thước)
    gate_px: Optional[float] = None   # bán kính tìm ghép riêng

    @property
    def diag(self) -> float:
        return math.hypot(self.w, self.h)


@dataclass
class ReferenceBoard:
    board_id: str
    image_size: tuple[int, int]            # (width, height) của ảnh chuẩn
    components: list[Component] = field(default_factory=list)
    image: Optional[str] = None            # tên file ảnh chuẩn (cạnh file json)
    notes: str = ""

    def expected_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.components:
            out[c.type] = out.get(c.type, 0) + 1
        return out

    def validate(self, class_names: list[str] | None = None) -> list[str]:
        """Trả về danh sách cảnh báo (rỗng nếu ổn)."""
        warns = []
        ids = [c.id for c in self.components]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            warns.append(f"ID trùng: {sorted(dup)}")
        if class_names:
            for c in self.components:
                if c.type not in class_names:
                    warns.append(f"{c.id}: loại '{c.type}' không nằm trong 19 lớp của model")
        W, H = self.image_size
        for c in self.components:
            if not (0 <= c.x <= W and 0 <= c.y <= H):
                warns.append(f"{c.id}: tọa độ ({c.x:.0f},{c.y:.0f}) nằm ngoài ảnh chuẩn")
            if c.w <= 0 or c.h <= 0:
                warns.append(f"{c.id}: kích thước không hợp lệ")
        return warns

    # ---------- I/O ----------
    def to_dict(self) -> dict:
        return {
            "board_id": self.board_id,
            "image": self.image,
            "image_size": list(self.image_size),
            "notes": self.notes,
            "components": [
                {k: (round(v, 2) if isinstance(v, float) else v) for k, v in asdict(c).items()
                 if not (k in ("tol_px", "gate_px") and v is None)}
                for c in self.components
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "ReferenceBoard":
        comps = [Component(**c) for c in d["components"]]
        return cls(board_id=d["board_id"], image_size=tuple(d["image_size"]), components=comps,
                   image=d.get("image"), notes=d.get("notes", ""))

    @classmethod
    def load(cls, path: str | Path) -> "ReferenceBoard":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
