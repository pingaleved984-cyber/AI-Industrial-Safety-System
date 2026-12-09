import pytest

from risk_engine import calculate_risk, classify_risk


def test_no_violation_is_low():
    assert calculate_risk(zone_violation=False) == (0, "LOW")


def test_original_call_still_works():
    # Old code calls calculate_risk(zone_violation, ppe_violation)
    score, level = calculate_risk(True, False)
    assert level == "HIGH" and score == 70


def test_generic_ppe_violation_is_medium():
    assert calculate_risk(False, True) == (40, "MEDIUM")


@pytest.mark.parametrize("missing, expected", [
    (["hardhat"], (40, "MEDIUM")),
    (["vest"], (25, "LOW")),
    (["hardhat", "vest"], (65, "MEDIUM")),
])
def test_missing_items(missing, expected):
    assert calculate_risk(False, missing_ppe=missing) == expected


def test_zone_plus_missing_helmet_is_capped():
    assert calculate_risk(True, missing_ppe=["hardhat"]) == (100, "HIGH")


def test_more_workers_raise_score():
    one, _ = calculate_risk(False, missing_ppe=["vest"], ppe_violators=1)
    three, _ = calculate_risk(False, missing_ppe=["vest"], ppe_violators=3)
    assert three == one + 20


def test_dwell_time_adds_points():
    short, _ = calculate_risk(True, seconds_in_zone=2)
    long, _ = calculate_risk(True, seconds_in_zone=15)
    assert long == short + 10


def test_score_never_exceeds_100():
    score, _ = calculate_risk(True, missing_ppe=["hardhat", "vest", "mask"],
                              ppe_violators=5, workers_in_zone=5, seconds_in_zone=60)
    assert score == 100


@pytest.mark.parametrize("score, level", [(0, "LOW"), (39, "LOW"), (40, "MEDIUM"),
                                          (69, "MEDIUM"), (70, "HIGH"), (100, "HIGH")])
def test_thresholds(score, level):
    assert classify_risk(score) == level


def test_import_prints_nothing(capsys):
    import importlib
    import risk_engine
    importlib.reload(risk_engine)
    assert capsys.readouterr().out == ""
