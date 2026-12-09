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


# ---------------------------------------------------------------- zone check point
from ppe_detector import Worker  # noqa: E402
from safety_monitor import zone_check_point  # noqa: E402


def test_auto_uses_feet_when_visible():
    worker = Worker(1, (100, 100, 200, 400), 0.9)          # frame height 480, feet visible
    point, mode = zone_check_point(worker, "auto", 480)
    assert mode == "foot" and point == (150.0, 400.0)


def test_auto_uses_center_when_feet_cut_off():
    worker = Worker(1, (100, 50, 500, 480), 0.9)           # box touches bottom edge (webcam close-up)
    point, mode = zone_check_point(worker, "auto", 480)
    assert mode == "center" and point == (300.0, 265.0)


def test_forced_modes():
    worker = Worker(1, (100, 50, 500, 480), 0.9)
    assert zone_check_point(worker, "foot", 480)[1] == "foot"
    assert zone_check_point(worker, "center", 480)[1] == "center"


def test_webcam_close_up_now_triggers_zone():
    # Person close to the camera, body centre inside the right-hand zone,
    # box running off the bottom of the frame (the case seen on the laptop webcam).
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [person(300, 60, 640, 480)]
    saved = []
    _, result = make_monitor(persons, [], saved).process(frame, "camera:0")
    assert result.zone_violation
    assert saved[0]["incident_type"] == "RESTRICTED_ZONE"


def test_webcam_close_up_outside_zone():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [person(60, 60, 380, 480)]                    # centre x = 220 px (34 %)
    saved = []
    _, result = make_monitor(persons, [], saved).process(frame, "camera:0")
    assert not result.zone_violation and saved == []


# ---------------------------------------------------------------- draw-zone saving
from config_loader import save_zone_polygon  # noqa: E402


def test_save_zone_polygon_keeps_comments(tmp_path):
    from config_loader import CONFIG_PATH
    copy = tmp_path / "config.yaml"
    copy.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    save_zone_polygon([(0.1, 0.2), (0.5, 0.2), (0.5, 0.8)], copy)
    text = copy.read_text(encoding="utf-8")
    assert "# Which point of a worker" in text                # comments kept
    config = load_config(copy)
    assert config["restricted_zone"]["polygon"] == [[0.1, 0.2], [0.5, 0.2], [0.5, 0.8]]
    assert config["required_ppe"] == ["hardhat", "vest"]      # rest unchanged
