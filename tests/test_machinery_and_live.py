import json
import time

import numpy as np

from config_loader import load_config
from live_status import LiveWriter, read_live
from ppe_detector import Detection, assign_ppe_to_workers
from risk_engine import calculate_risk
from safety_monitor import (
    SafetyMonitor, box_gap, condition_for, incident_type_of, nearest_machine,
)


def machine(name, box, conf=0.9):
    return Detection(name, conf, box)


# ---------------------------------------------------------------- geometry
def test_box_gap():
    assert box_gap((0, 0, 10, 10), (5, 5, 20, 20)) == 0          # overlapping
    assert box_gap((0, 0, 10, 10), (13, 0, 20, 10)) == 3          # side by side
    assert box_gap((0, 0, 10, 10), (13, 14, 20, 20)) == 5         # diagonal 3-4-5


def test_near_and_far_relative_to_worker_height():
    excavator = machine("Excavator", (300, 100, 600, 400))
    worker_near = (200, 100, 260, 400)        # height 300, gap 40 < 150
    worker_far = (0, 100, 60, 400)            # gap 240 > 150
    assert nearest_machine(worker_near, [excavator], 0.5).class_name == "Excavator"
    assert nearest_machine(worker_far, [excavator], 0.5) is None


def test_operator_in_cab_is_not_flagged():
    excavator = machine("Excavator", (100, 100, 500, 400))
    operator = (250, 120, 320, 260)           # inside, feet far above the ground line
    assert nearest_machine(operator, [excavator], 0.5) is None


def test_worker_at_machine_door_is_flagged():
    loader = machine("wheel loader", (100, 100, 500, 400))
    at_door = (250, 180, 320, 390)            # inside the box but feet at ground level
    assert nearest_machine(at_door, [loader], 0.5) is not None


# ---------------------------------------------------------------- risk + naming
def test_machinery_risk_points():
    assert calculate_risk(False, near_machinery=True) == (40, "MEDIUM")
    assert calculate_risk(False, near_machinery=True, missing_ppe=["hardhat"]) == (80, "HIGH")


def test_condition_names():
    assert condition_for(False, False, True) == "MACHINERY_PROXIMITY"
    assert condition_for(True, False, True) == "RESTRICTED_ZONE+MACHINERY"
    assert incident_type_of("RESTRICTED_ZONE+MACHINERY") == "RESTRICTED_ZONE"
    assert condition_for(False, False, False) is None


# ---------------------------------------------------------------- monitor
class SceneDetector:
    def __init__(self, persons, ppe, others):
        self.persons, self.ppe, self.others = persons, ppe, others

    def detect(self, frame):
        workers, unassigned = assign_ppe_to_workers(self.persons, self.ppe)
        return workers, unassigned, self.persons + self.ppe + self.others


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_monitor_logs_machinery_incident():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [Detection("Person", 0.9, (40, 150, 100, 400))]          # outside the zone
    excavator = machine("Excavator", (110, 200, 330, 420))
    config = load_config()
    config["incidents"].update(confirm_frames=1, cooldown_seconds=0, save_snapshots=False)
    saved = []
    monitor = SafetyMonitor(config, SceneDetector(persons, [], [excavator]),
                            save_incident=lambda **kw: saved.append(kw) or 1, clock=FakeClock())
    annotated, result = monitor.process(frame, "camera:0")
    assert result.workers_near_machinery == 1
    assert result.risk_level == "MEDIUM"
    assert saved[0]["incident_type"] == "MACHINERY_PROXIMITY"
    assert "Excavator" in saved[0]["description"]


def test_machinery_can_be_switched_off():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [Detection("Person", 0.9, (40, 150, 100, 400))]
    config = load_config()
    config["machinery"]["enabled"] = False
    config["incidents"].update(confirm_frames=1, save_snapshots=False)
    monitor = SafetyMonitor(config, SceneDetector(persons, [], [machine("Excavator", (110, 200, 330, 420))]),
                            save_incident=None, clock=FakeClock())
    _, result = monitor.process(frame)
    assert result.workers_near_machinery == 0 and result.condition is None


# ---------------------------------------------------------------- live feed
def test_live_writer_and_reader(tmp_path):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    persons = [Detection("Person", 0.9, (400, 150, 500, 400))]
    config = load_config()
    config["incidents"].update(save_snapshots=False)
    monitor = SafetyMonitor(config, SceneDetector(persons, [], []), clock=FakeClock())
    annotated, result = monitor.process(frame)

    writer = LiveWriter(interval_seconds=0, directory=tmp_path)
    assert writer.update(annotated, result, "camera:0", 12.3, monitor.required)
    status, jpeg, live = read_live(tmp_path)
    assert live and jpeg[:2] == b"\xff\xd8"                       # a JPEG image
    assert status["risk_level"] == "HIGH" and status["workers_in_zone"] == 1
    assert status["workers"][0]["in_zone"] is True

    writer.stop()
    _, _, live = read_live(tmp_path)
    assert live is False                                          # dashboard shows OFFLINE


def test_live_reader_handles_missing_and_stale(tmp_path):
    assert read_live(tmp_path) == (None, None, False)
    (tmp_path / "latest.json").write_text(json.dumps({"running": True, "updated_epoch": time.time() - 60}))
    _, _, live = read_live(tmp_path)
    assert live is False                                          # older than 5 s


def test_live_writer_rate_limit(tmp_path):
    clock = FakeClock()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    config = load_config()
    config["incidents"].update(save_snapshots=False)
    monitor = SafetyMonitor(config, SceneDetector([], [], []), clock=FakeClock())
    annotated, result = monitor.process(frame)
    writer = LiveWriter(interval_seconds=0.5, directory=tmp_path, clock=clock)
    assert writer.update(annotated, result, "x", None, monitor.required)
    assert not writer.update(annotated, result, "x", None, monitor.required)   # too soon
    clock.now = 1.0
    assert writer.update(annotated, result, "x", None, monitor.required)
