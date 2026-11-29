"""Kiểm thử tích hợp: Homography THẬT + detection mô phỏng -> kết quả khớp đáp án đã chèn."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import pytest

from src.detection.json_detector import load_detections
from src.pipeline import Inspector

S = ROOT / "samples"
TRUTH = json.loads((S / "ground_truth.json").read_text())


@pytest.fixture(scope="module")
def inspector():
    return Inspector.from_files(S / "pcb_reference.json", None)


@pytest.mark.parametrize("case", sorted(TRUTH))
def test_case(inspector, case):
    img = cv2.imread(str(S / f"{case}.jpg"))
    out = inspector.inspect(img, detections=load_detections(S / f"{case}.detections.json"), draw=False)
    assert out.used_homography, out.warning
    got = sorted((f.status.value, f.slot_id) for f in out.result.findings
                 if f.status.value not in ("PASS", "UNCERTAIN"))
    want = sorted((s, i) for s, i in TRUTH[case]["ground_truth"])
    assert got == want
    assert out.result.verdict == ("FAIL" if want else "PASS")


def test_no_homography_breaks_tilted_view(inspector):
    img = cv2.imread(str(S / "02_good_strong_tilt.jpg"))
    out = inspector.inspect(img, use_homography=False,
                            detections=load_detections(S / "02_good_strong_tilt.detections.json"), draw=False)
    assert out.result.verdict == "FAIL"     # không căn chỉnh -> báo lỗi oan hàng loạt
