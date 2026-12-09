import numpy as np

from alerts import AlertManager
from config_loader import load_config
from ppe_detector import Detection, Worker, assign_ppe_to_workers
from safety_monitor import SafetyMonitor
from tracker import WorkerTracker, iou


# ---------------------------------------------------------------- IoU / tracker
def test_iou_values():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def workers_at(*boxes):
    return [Worker(i + 1, box, 0.9) for i, box in enumerate(boxes)]


def test_ids_stay_stable_while_people_move():
    tracker = WorkerTracker()
    first = workers_at((0, 0, 100, 200), (300, 0, 400, 200))
    tracker.update(first)
    ids = [w.track_id for w in first]
    # both move a little, and the detector lists them in the other order
    moved = workers_at((310, 5, 410, 205), (5, 5, 105, 205))
    tracker.update(moved)
    assert moved[0].track_id == ids[1] and moved[1].track_id == ids[0]


def test_new_person_gets_new_id_and_lost_person_is_forgotten():
    tracker = WorkerTracker(max_missing=2)
    a = workers_at((0, 0, 100, 200))
    tracker.update(a)
    for _ in range(3):
        tracker.update([])
    assert tracker.tracks == {}
    b = workers_at((0, 0, 100, 200))
    tracker.update(b)
    assert b[0].track_id != a[0].track_id


def test_short_gap_keeps_id():
    tracker = WorkerTracker(max_missing=5)
    a = workers_at((0, 0, 100, 200))
    tracker.update(a)
    tracker.update([])            # detector missed the person for one frame
    b = workers_at((2, 2, 102, 202))
    tracker.update(b)
    assert b[0].track_id == a[0].track_id


# ---------------------------------------------------------------- per-person incidents
class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class SequenceDetector:
    """Returns a different scene for each frame."""

    def __init__(self, scenes):
        self.scenes, self.i = scenes, 0

    def detect(self, frame):
        persons, ppe = self.scenes[min(self.i, len(self.scenes) - 1)]
        self.i += 1
        workers, unassigned = assign_ppe_to_workers(persons, ppe)
        return workers, unassigned, persons + ppe


def person(x1, y1, x2, y2):
    return Detection("Person", 0.9, (x1, y1, x2, y2))


def no_helmet(x1, y1, x2, y2):
    return Detection("NO-Hardhat", 0.8, (x1, y1, x2, y2))


def make(scenes, saved, alerts=None, clock=None):
    config = load_config()
    config["incidents"].update(confirm_frames=2, cooldown_seconds=10, save_snapshots=False)
    return SafetyMonitor(config, SequenceDetector(scenes),
                         save_incident=lambda **kw: saved.append(kw) or len(saved),
                         clock=clock or FakeClock(), alert=alerts)


def test_two_people_without_helmets_give_two_incidents_once():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    scene = ([person(20, 100, 120, 400), person(150, 100, 250, 400)],
             [no_helmet(50, 100, 90, 140), no_helmet(180, 100, 220, 140)])
    saved = []
    monitor = make([scene] * 10, saved)
    for _ in range(10):
        monitor.process(frame, "camera:0")
    assert len(saved) == 2                                   # one per person, not per frame
    assert {" ".join(s["description"].split()[:3]) for s in saved} == {"Worker ID 1", "Worker ID 2"}
    assert all(s["incident_type"] == "PPE_VIOLATION" for s in saved)


def test_time_in_zone_per_person_raises_risk():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    in_zone = ([person(400, 150, 500, 400)], [])             # foot point inside default zone
    clock = FakeClock()
    saved = []
    monitor = make([in_zone] * 30, saved, clock=clock)
    _, first = monitor.process(frame, "camera:0")
    clock.now = 12.0
    _, later = monitor.process(frame, "camera:0")
    assert later.workers[0].seconds_in_zone == 12.0
    assert later.risk_score == first.risk_score + 10         # dwell bonus


def test_alert_called_for_high_risk_only():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    zone_scene = ([person(400, 150, 500, 400)], [])
    sent = []
    config = load_config()
    config["alerts"].update(sound=False, min_seconds_between=0)
    manager = AlertManager(config)
    manager.telegram = True
    manager._sender = sent.append
    original_call = manager.__call__

    calls = []

    def alert(incident):
        calls.append(incident)
        return original_call(incident)

    saved = []
    monitor = make([zone_scene] * 5, saved, alerts=alert)
    for _ in range(5):
        monitor.process(frame, "camera:0")
    assert len(calls) == 1 and calls[0]["risk_level"] == "HIGH"
    import time
    time.sleep(0.2)                                          # sender runs in a thread
    assert len(sent) == 1


def test_alert_manager_levels_and_gap():
    config = load_config()
    config["alerts"].update(sound=False, telegram=False, min_level="HIGH", min_seconds_between=30)
    manager = AlertManager(config)
    assert manager({"risk_level": "MEDIUM"}) is False
    assert manager({"risk_level": "HIGH"}) is True
    assert manager({"risk_level": "HIGH"}) is False          # within 30 s gap


def test_missing_secrets_disables_telegram(tmp_path, monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    config = load_config()
    config["alerts"]["telegram"] = True
    manager = AlertManager(config, secrets_path=tmp_path / "none.yaml")
    assert manager.telegram is False
