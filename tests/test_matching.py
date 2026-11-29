import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.matching.component_matching import MappedDet, MatchParams, Status, match_components
from src.reference.board import Component, ReferenceBoard


def board():
    comps = [Component("R1", "Resistor", 100, 100, 40, 20),
             Component("C1", "Capacitor", 300, 100, 30, 30),
             Component("U1", "IC", 200, 300, 100, 60),
             Component("LED1", "LED", 400, 300, 26, 18)]
    return ReferenceBoard("T", (600, 500), comps)


def perfect():
    return [MappedDet("Resistor", .9, 100, 100, 0), MappedDet("Capacitor", .9, 300, 100, 1),
            MappedDet("IC", .9, 200, 300, 2), MappedDet("LED", .9, 400, 300, 3)]


def statuses(res):
    return sorted((f.status.value, f.slot_id) for f in res.findings if f.status != Status.PASS)


def test_all_pass():
    r = match_components(board(), perfect())
    assert r.verdict == "PASS" and r.summary()["PASS"] == 4


def test_pass_with_small_noise():
    d = perfect()
    d[0].x += 5; d[2].y -= 8
    assert match_components(board(), d).verdict == "PASS"


def test_missing():
    r = match_components(board(), perfect()[:2] + perfect()[3:])
    assert r.verdict == "FAIL" and statuses(r) == [("MISSING", "U1")]


def test_extra():
    d = perfect() + [MappedDet("Resistor", .8, 500, 450, 4)]
    r = match_components(board(), d)
    assert r.verdict == "FAIL" and [f.status for f in r.findings if f.status != Status.PASS] == [Status.EXTRA]


def test_wrong_type():
    d = perfect(); d[1] = MappedDet("Diode", .9, 300, 100, 1)
    assert statuses(match_components(board(), d)) == [("WRONG_TYPE", "C1")]


def test_wrong_position_within_gate():
    d = perfect(); d[0].x += 45            # tol = 0.5*diag(44.7)=22 ; gate = 2*diag=89
    r = match_components(board(), d)
    assert statuses(r) == [("WRONG_POSITION", "R1")]


def test_far_move_is_missing_plus_extra():
    d = perfect(); d[0].x += 300
    r = match_components(board(), d)
    assert statuses(r) == [("EXTRA", None), ("MISSING", "R1")]


def test_weak_detection_confirms_slot_not_extra():
    d = perfect(); d[2].conf = 0.15        # yếu nhưng đúng loại & vị trí -> không MISSING
    r = match_components(board(), d)
    assert r.verdict == "PASS"


def test_weak_wrong_type_is_ignored():
    d = perfect(); d[1] = MappedDet("Diode", .2, 300, 100, 1)   # yếu & sai loại -> coi như không thấy
    assert statuses(match_components(board(), d)) == [("MISSING", "C1")]


def test_weak_extra_ignored():
    d = perfect() + [MappedDet("Resistor", .2, 500, 450, 4)]
    assert match_components(board(), d).verdict == "PASS"


def test_confusable_low_conf_is_uncertain():
    d = perfect(); d[0] = MappedDet("Inductor", .45, 100, 100, 0)
    r = match_components(board(), d)
    assert r.verdict == "REVIEW" and statuses(r) == [("UNCERTAIN", "R1")]


def test_confusable_high_conf_is_wrong_type():
    d = perfect(); d[0] = MappedDet("Inductor", .9, 100, 100, 0)
    assert match_components(board(), d).verdict == "FAIL"


def test_one_detection_not_used_twice():
    # hai vị trí chuẩn cùng loại gần nhau, chỉ có một detection -> một PASS + một MISSING
    b = ReferenceBoard("T", (600, 500), [Component("R1", "Resistor", 100, 100, 40, 20),
                                         Component("R2", "Resistor", 140, 100, 40, 20)])
    r = match_components(b, [MappedDet("Resistor", .9, 100, 100, 0)])
    assert r.summary()["PASS"] == 1 and r.summary()["MISSING"] == 1


def test_empty_detections():
    r = match_components(board(), [])
    assert r.summary()["MISSING"] == 4 and r.verdict == "FAIL"


def test_counts():
    d = perfect() + [MappedDet("Resistor", .8, 500, 450, 4)]
    t = {row["class"]: row for row in match_components(board(), d).count_table()}
    assert t["Resistor"]["expected"] == 1 and t["Resistor"]["found"] == 2 and t["Resistor"]["diff"] == 1
