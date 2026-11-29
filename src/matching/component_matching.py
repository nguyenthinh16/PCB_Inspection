"""So khớp detection (đã đưa về hệ tọa độ chuẩn) với cấu hình PCB chuẩn và phân loại lỗi.

Quy trình:
 1. Lọc detection theo hai ngưỡng tin cậy:
      - "chắc chắn"  : conf >= conf_thr   -> được phép tạo lỗi EXTRA / WRONG_TYPE / WRONG_POSITION
      - "yếu"        : conf_low <= conf < conf_thr -> CHỈ được dùng để xác nhận vị trí chuẩn
                       đúng loại (tránh báo MISSING oan), không bao giờ tạo lỗi.
 2. Ghép tối ưu toàn cục (Hungarian) giữa vị trí chuẩn và detection. Mỗi bên được ghép tối đa 1 lần
    nên một linh kiện không bị đếm vào nhiều lỗi. Chi phí = khoảng cách chuẩn hóa + phạt nếu khác loại,
    và chỉ ghép khi khoảng cách <= gate.
 3. Gán trạng thái:
      cặp ghép, khác loại                     -> WRONG_TYPE (hoặc UNCERTAIN nếu hai loại dễ nhầm và conf thấp)
      cặp ghép, cùng loại, khoảng cách > tol  -> WRONG_POSITION
      cặp ghép, cùng loại, khoảng cách <= tol -> PASS
      vị trí chuẩn không ghép được            -> MISSING
      detection chắc chắn không ghép được     -> EXTRA
    Linh kiện lệch xa hơn gate sẽ thành MISSING (vị trí cũ) + EXTRA (vị trí mới); tăng gate_ratio nếu
    muốn báo là WRONG_POSITION cho độ lệch lớn.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.reference.board import ReferenceBoard


class Status(str, Enum):
    PASS = "PASS"
    MISSING = "MISSING"
    EXTRA = "EXTRA"
    WRONG_TYPE = "WRONG_TYPE"
    WRONG_POSITION = "WRONG_POSITION"
    UNCERTAIN = "UNCERTAIN"


ERROR_STATUSES = (Status.MISSING, Status.EXTRA, Status.WRONG_TYPE, Status.WRONG_POSITION)

DEFAULT_CONFUSABLE = (
    ("Resistor", "Capacitor", "Inductor"),
    ("LED", "Diode"),
    ("Transistor", "Regulator"),
    ("Button", "Switch"),
    ("Pin Header", "Connector"),
)


@dataclass
class MatchParams:
    conf_thr: float = 0.35                  # ngưỡng detection "chắc chắn"
    conf_low: float = 0.10                  # ngưỡng thấp nhất còn dùng để xác nhận vị trí chuẩn
    class_conf_thr: dict[str, float] = field(default_factory=dict)  # ghi đè theo lớp (vd Inductor khó hơn)
    tol_ratio: float = 0.5                  # dung sai vị trí = tol_ratio * đường chéo bbox chuẩn
    gate_ratio: float = 2.0                 # bán kính tìm ghép   = gate_ratio * đường chéo bbox chuẩn
    min_tol_px: float = 6.0
    type_penalty: float = 0.5               # phạt chi phí khi khác loại (ưu tiên ghép cùng loại)
    weak_penalty: float = 0.1
    confusable_groups: tuple[tuple[str, ...], ...] = DEFAULT_CONFUSABLE
    uncertain_conf: float = 0.60            # nhầm loại trong nhóm dễ nhầm + conf < ngưỡng -> UNCERTAIN

    def thr_for(self, cls_name: str) -> float:
        return self.class_conf_thr.get(cls_name, self.conf_thr)


@dataclass
class MappedDet:
    """Detection đã ở hệ tọa độ chuẩn."""
    cls_name: str
    conf: float
    x: float
    y: float
    index: int = -1            # chỉ số trong danh sách detection gốc (để vẽ lại)


@dataclass
class Finding:
    status: Status
    slot_id: Optional[str] = None
    expected_type: Optional[str] = None
    found_type: Optional[str] = None
    det_index: Optional[int] = None
    dist_px: Optional[float] = None
    conf: Optional[float] = None
    ref_xy: Optional[tuple[float, float]] = None
    det_xy: Optional[tuple[float, float]] = None

    def describe(self) -> str:
        s = self.status.value
        if self.status == Status.MISSING:
            return f"{self.slot_id}: thiếu {self.expected_type}"
        if self.status == Status.EXTRA:
            return f"Thừa {self.found_type} tại ({self.det_xy[0]:.0f},{self.det_xy[1]:.0f})"
        if self.status in (Status.WRONG_TYPE, Status.UNCERTAIN):
            return f"{self.slot_id}: cần {self.expected_type}, thấy {self.found_type} (conf {self.conf:.2f})"
        if self.status == Status.WRONG_POSITION:
            return f"{self.slot_id}: {self.expected_type} lệch {self.dist_px:.0f}px"
        return f"{self.slot_id}: {self.expected_type} OK"

    def to_row(self) -> dict:
        return {"status": self.status.value, "slot": self.slot_id, "expected": self.expected_type,
                "found": self.found_type, "conf": None if self.conf is None else round(self.conf, 3),
                "offset_px": None if self.dist_px is None else round(self.dist_px, 1),
                "ref_x": None if self.ref_xy is None else round(self.ref_xy[0], 1),
                "ref_y": None if self.ref_xy is None else round(self.ref_xy[1], 1),
                "note": self.describe()}


@dataclass
class InspectionResult:
    verdict: str                                # PASS / FAIL / REVIEW
    findings: list[Finding]
    counts_expected: dict[str, int]
    counts_found: dict[str, int]

    def by_status(self, status: Status) -> list[Finding]:
        return [f for f in self.findings if f.status == status]

    def summary(self) -> dict[str, int]:
        out = {s.value: 0 for s in Status}
        for f in self.findings:
            out[f.status.value] += 1
        return out

    def count_table(self) -> list[dict]:
        rows = []
        for c in sorted(set(self.counts_expected) | set(self.counts_found)):
            e, f = self.counts_expected.get(c, 0), self.counts_found.get(c, 0)
            rows.append({"class": c, "expected": e, "found": f, "diff": f - e})
        return rows


def _in_same_group(a: str, b: str, groups) -> bool:
    return any(a in g and b in g for g in groups)


def match_components(ref: ReferenceBoard, dets: list[MappedDet],
                     params: MatchParams | None = None) -> InspectionResult:
    p = params or MatchParams()
    slots = ref.components
    pool = [d for d in dets if d.conf >= p.conf_low]
    strong = [d.conf >= p.thr_for(d.cls_name) for d in pool]

    tol = np.array([c.tol_px if c.tol_px else max(p.min_tol_px, p.tol_ratio * c.diag) for c in slots])
    gate = np.array([c.gate_px if c.gate_px else max(2 * tol_i, p.gate_ratio * c.diag)
                     for c, tol_i in zip(slots, tol)])

    BIG = 1e9
    n_s, n_d = len(slots), len(pool)
    dist = np.zeros((n_s, n_d))
    cost = np.full((n_s, n_d), BIG)
    for i, s in enumerate(slots):
        for j, d in enumerate(pool):
            dd = math.hypot(d.x - s.x, d.y - s.y)
            dist[i, j] = dd
            if dd > gate[i]:
                continue
            same = d.cls_name == s.type
            if not strong[j] and not same:          # detection yếu chỉ được xác nhận đúng loại
                continue
            c = dd / gate[i]
            if not same:
                c += p.type_penalty
            if not strong[j]:
                c += p.weak_penalty
            cost[i, j] = c

    pairs: list[tuple[int, int]] = []
    if n_s and n_d:
        # thay BIG bằng giá trị lớn hữu hạn để linear_sum_assignment luôn có nghiệm, rồi loại các cặp BIG
        r, c = linear_sum_assignment(cost)
        pairs = [(i, j) for i, j in zip(r, c) if cost[i, j] < BIG]

    findings: list[Finding] = []
    used_s, used_d = set(), set()
    for i, j in pairs:
        s, d = slots[i], pool[j]
        used_s.add(i); used_d.add(j)
        base = dict(slot_id=s.id, expected_type=s.type, found_type=d.cls_name, det_index=d.index,
                    dist_px=float(dist[i, j]), conf=d.conf, ref_xy=(s.x, s.y), det_xy=(d.x, d.y))
        if d.cls_name != s.type:
            if _in_same_group(s.type, d.cls_name, p.confusable_groups) and d.conf < p.uncertain_conf:
                findings.append(Finding(Status.UNCERTAIN, **base))
            else:
                findings.append(Finding(Status.WRONG_TYPE, **base))
        elif dist[i, j] > tol[i]:
            findings.append(Finding(Status.WRONG_POSITION, **base))
        else:
            findings.append(Finding(Status.PASS, **base))

    for i, s in enumerate(slots):
        if i not in used_s:
            findings.append(Finding(Status.MISSING, slot_id=s.id, expected_type=s.type, ref_xy=(s.x, s.y)))
    for j, d in enumerate(pool):
        if j not in used_d and strong[j]:
            findings.append(Finding(Status.EXTRA, found_type=d.cls_name, det_index=d.index,
                                    conf=d.conf, det_xy=(d.x, d.y)))

    counts_found: dict[str, int] = {}
    for d, st in zip(pool, strong):
        if st:
            counts_found[d.cls_name] = counts_found.get(d.cls_name, 0) + 1

    if any(f.status in ERROR_STATUSES for f in findings):
        verdict = "FAIL"
    elif any(f.status == Status.UNCERTAIN for f in findings):
        verdict = "REVIEW"
    else:
        verdict = "PASS"
    order = {s: k for k, s in enumerate([Status.MISSING, Status.WRONG_TYPE, Status.WRONG_POSITION,
                                         Status.EXTRA, Status.UNCERTAIN, Status.PASS])}
    findings.sort(key=lambda f: (order[f.status], f.slot_id or ""))
    return InspectionResult(verdict, findings, ref.expected_counts(), counts_found)
