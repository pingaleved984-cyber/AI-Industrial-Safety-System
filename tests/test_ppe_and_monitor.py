import numpy as np

from config_loader import load_config
from ppe_detector import Detection, assign_ppe_to_workers, unassigned_violations
from safety_monitor import IncidentTracker, SafetyMonitor, point_in_zone, zone_to_pixels


# ---------------------------------------------------------------- PPE matching
def person(x1, y1, x2, y2, conf=0.9):
    return Detection("Person", conf, (x1, y1, x2, y2))


def item(name, x1, y1, x2, y2, conf=0.8):
    return Detection(name, conf, (x1, y1, x2, y2))


def test_helmet_and_vest_assigned_to_correct_worker():
    persons = [person(0, 0, 100, 300), person(200, 0, 300, 300)]
    ppe = [
        item("Hardhat", 30, 0, 70, 40),          # worker 1 head
        item("NO-Safety Vest", 20, 100, 80, 200),  # worker 1 body
        item("NO-Hardhat", 230, 0, 270, 40),     # worker 2 head
        item("Safety Vest", 220, 100, 280, 200),   # worker 2 body
    ]
    workers, unassigned = assign_ppe_to_workers(persons, ppe)
    w1, w2 = workers
    assert w1.status("hardhat") == "worn" and w1.status("vest") == "missing"
    assert w2.status("hardhat") == "missing" and w2.status("vest") == "worn"
    assert unassigned == []


def test_unknown_when_nothing_detected():
    workers, _ = assign_ppe_to_workers([person(0, 0, 100, 300)], [])
    assert workers[0].status("hardhat") == "unknown"
    assert workers[0].missing_items(["hardhat", "vest"]) == []


def test_most_confident_evidence_wins():
    ppe = [item("Hardhat", 30, 0, 70, 40, conf=0.4), item("NO-Hardhat", 30, 0, 70, 40, conf=0.7)]
    workers, _ = assign_ppe_to_workers([person(0, 0, 100, 300)], ppe)
    assert workers[0].status("hardhat") == "missing"


def test_helmet_slightly_above_box_still_counts():
    # Helmet centre 10 px above the person box (within 10 % tolerance)
    workers, _ = assign_ppe_to_workers([person(0, 50, 100, 350)], [item("Hardhat", 30, 20, 70, 60)])
    assert workers[0].status("hardhat") == "worn"


def test_orphan_no_helmet_is_reported():
    _, unassigned = assign_ppe_to_workers([], [item("NO-Hardhat", 0, 0, 10, 10)])
    assert unassigned_violations(unassigned, ["hardhat", "vest"]) == ["hardhat"]


# ---------------------------------------------------------------- zone
def test_zone_uses_foot_point():
    zone = zone_to_pixels([[0.5, 0.5], [1, 0.5], [1, 1], [0.5, 1]], 100, 100)
    assert point_in_zone((75, 90), zone)
    assert not point_in_zone((25, 90), zone)
    assert point_in_zone((50, 50), zone)  # on the edge counts


# ---------------------------------------------------------------- incidents
class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_tracker_needs_confirmation_frames():
    tracker = IncidentTracker(confirm_frames=3, cooldown_seconds=10, clock=FakeClock())
    assert tracker.update("RESTRICTED_ZONE") is None
    assert tracker.update("RESTRICTED_ZONE") is None
    assert tracker.update("RESTRICTED_ZONE") == "RESTRICTED_ZONE"
    assert tracker.update("RESTRICTED_ZONE") is None  # logged once per event


def test_tracker_ignores_flicker():
    tracker = IncidentTracker(confirm_frames=3, cooldown_seconds=0, clock=FakeClock())
    for _ in range(10):
        assert tracker.update("PPE_VIOLATION") in (None, "PPE_VIOLATION")
        assert tracker.update(None) is None
    assert tracker._active is None


def test_tracker_cooldown():
    clock = FakeClock()
    tracker = IncidentTracker(confirm_frames=1, cooldown_seconds=10, clock=clock)
    assert tracker.update("RESTRICTED_ZONE") == "RESTRICTED_ZONE"
    tracker.update(None)
    clock.now = 5
    assert tracker.update("RESTRICTED_ZONE") is None      # inside cooldown
    tracker.update(None)
    clock.now = 20
    assert tracker.update("RESTRICTED_ZONE") == "RESTRICTED_ZONE"


def test_tracker_logs_escalation():
    tracker = IncidentTracker(confirm_frames=1, cooldown_seconds=10, clock=FakeClock())
    assert tracker.update("RESTRICTED_ZONE") == "RESTRICTED_ZONE"
    assert tracker.update("ZONE_AND_PPE") == "ZONE_AND_PPE"


# ---------------------------------------------------------------- monitor
class FakeDetector:
    def __init__(self, persons, ppe):
        self.persons, self.ppe = persons, ppe

    def detect(self, frame):
        workers, unassigned = assign_ppe_to_workers(self.persons, self.ppe)
        return workers, unassigned, self.persons + self.ppe


def make_monitor(persons, ppe, saved):
    config = load_config()
    config["incidents"].update(confirm_frames=1, cooldown_seconds=0, save_snapshots=False)
    return SafetyMonitor(config, FakeDetector(persons, ppe),
                         save_incident=lambda **kw: saved.append(kw) or len(saved),
                         clock=FakeClock())


def test_monitor_zone_and_ppe_incident():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Person standing inside the default zone (x 55-95 %, y 25-90 %)
    persons = [person(400, 150, 500, 400)]
    ppe = [item("NO-Hardhat", 430, 150, 470, 190)]
    saved = []
    annotated, result = make_monitor(persons, ppe, saved).process(frame, "test")
    assert result.zone_violation and result.missing_items == {"hardhat"}
    assert result.risk_level == "HIGH"
    assert saved[0]["incident_type"] == "ZONE_AND_PPE"
    assert saved[0]["ppe_missing"] == ["hardhat"]
    assert annotated.shape == frame.shape


def test_monitor_safe_worker_logs_nothing():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [person(50, 150, 150, 400)]
    ppe = [item("Hardhat", 80, 150, 120, 190), item("Safety Vest", 70, 220, 130, 300)]
    saved = []
    _, result = make_monitor(persons, ppe, saved).process(frame, "test")
    assert result.condition is None and result.risk_score == 0
    assert saved == []
