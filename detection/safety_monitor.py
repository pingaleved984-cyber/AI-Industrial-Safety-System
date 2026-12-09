"""
SafetyMonitor: turns one video frame into safety decisions.

    frame -> PPE detector -> workers + PPE status
          -> restricted-zone check (worker's foot point inside polygon)
          -> risk engine
          -> incident logic (confirmation frames + cooldown)
          -> SQLite incident with snapshot

Kept separate from yolo_camera.py so it can be tested without a camera.
"""

import time
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from config_loader import project_path
from ppe_detector import ITEM_LABELS, unassigned_violations
from risk_engine import calculate_risk
from tracker import WorkerTracker

# BGR colours
GREEN = (0, 200, 0)
RED = (0, 0, 255)
ORANGE = (0, 165, 255)
YELLOW = (0, 215, 255)
WHITE = (255, 255, 255)

INCIDENT_DESCRIPTIONS = {
    "RESTRICTED_ZONE": "entered the restricted zone",
    "PPE_VIOLATION": "is missing required PPE",
    "ZONE_AND_PPE": "entered the restricted zone without required PPE",
    "MACHINERY_PROXIMITY": "came too close to heavy machinery",
}
PURPLE = (200, 60, 200)


@dataclass
class FrameResult:
    workers: list
    zone_polygon: np.ndarray
    zone_violation: bool
    workers_in_zone: int
    missing_items: set
    ppe_violators: int
    risk_score: int
    risk_level: str
    condition: str = None          # current incident type, or None
    incident_id: int = None        # set when an incident was logged this frame
    snapshot_path: str = None
    detections: list = field(default_factory=list)
    orphan_missing: list = field(default_factory=list)
    incident_ids: list = field(default_factory=list)
    seconds_in_zone: float = 0.0
    machines: list = field(default_factory=list)
    workers_near_machinery: int = 0

    @property
    def worker_count(self):
        return len(self.workers)


def zone_to_pixels(polygon, width, height):
    return np.array(
        [[int(x * width), int(y * height)] for x, y in polygon], dtype=np.int32
    )


FEET_VISIBLE_EDGE = 0.97   # a box reaching below 97 % of the frame height has its feet cut off


def zone_check_point(worker, mode, frame_height):
    """Return (point, used_mode) - the point of the worker tested against the zone."""
    if mode == "center":
        return worker.center_point, "center"
    if mode == "foot":
        return worker.foot_point, "foot"
    # auto: feet only when they are actually in the picture
    if worker.box[3] >= FEET_VISIBLE_EDGE * frame_height:
        return worker.center_point, "center"
    return worker.foot_point, "foot"


def point_in_zone(point, zone_pixels):
    return cv2.pointPolygonTest(zone_pixels, (float(point[0]), float(point[1])), False) >= 0


def condition_for(zone_violation, ppe_violation, near_machinery=False):
    """
    Name of the current condition. Being near machinery is added as a
    "+MACHINERY" suffix to the main condition, or is a condition of its own.
    """
    if zone_violation and ppe_violation:
        base = "ZONE_AND_PPE"
    elif zone_violation:
        base = "RESTRICTED_ZONE"
    elif ppe_violation:
        base = "PPE_VIOLATION"
    else:
        base = None
    if near_machinery:
        return f"{base}+MACHINERY" if base else "MACHINERY_PROXIMITY"
    return base


def incident_type_of(condition):
    return condition.split("+")[0] if condition else None


def box_gap(a, b):
    """Shortest distance between two boxes in pixels (0 when they overlap)."""
    dx = max(0.0, b[0] - a[2], a[0] - b[2])
    dy = max(0.0, b[1] - a[3], a[1] - b[3])
    return (dx * dx + dy * dy) ** 0.5


def inside_fraction(inner, outer):
    """Fraction of box `inner` that lies inside box `outer` (0 to 1)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def nearest_machine(worker_box, machines, distance_ratio, operator_overlap=0.85):
    """
    Return the closest machine a worker is "too close" to, or None.
    Distance is measured relative to the worker's height in the image, so
    the rule works for near and far workers alike: with distance_ratio 0.5 a
    worker is flagged when the gap to a machine is under half their height.
    A person almost completely inside a machine's box AND with their feet
    well above the machine's ground line (>= 20 % of its height) is treated
    as its operator sitting in the cab, and is not flagged for that machine.
    A person standing next to the machine has their feet near ground level.
    """
    height = max(1.0, worker_box[3] - worker_box[1])
    best = None
    for machine in machines:
        machine_height = max(1.0, machine.box[3] - machine.box[1])
        feet_above_ground = machine.box[3] - worker_box[3]
        if (inside_fraction(worker_box, machine.box) >= operator_overlap
                and feet_above_ground >= 0.2 * machine_height):
            continue    # operator in the cab
        gap = box_gap(worker_box, machine.box)
        if gap <= distance_ratio * height and (best is None or gap < best[0]):
            best = (gap, machine)
    return best[1] if best else None


class IncidentTracker:
    """
    Decides when a condition becomes a new incident.

    A condition must be seen for `confirm_frames` consecutive frames
    (filters single-frame detection flicker), must differ from the
    condition already logged, and must respect a per-type cooldown.
    """

    def __init__(self, confirm_frames=3, cooldown_seconds=10.0, clock=time.monotonic):
        self.confirm_frames = max(1, int(confirm_frames))
        self.cooldown_seconds = float(cooldown_seconds)
        self.clock = clock
        self.reset()

    def reset(self):
        self._candidate = None
        self._streak = 0
        self._active = None
        self._last_logged = {}

    def update(self, condition):
        """Return the condition to log now, or None."""
        if condition == self._candidate:
            self._streak += 1
        else:
            self._candidate, self._streak = condition, 1

        if self._streak < self.confirm_frames:
            return None

        if condition is None:
            self._active = None
            return None

        if condition == self._active:
            return None

        now = self.clock()
        last = self._last_logged.get(condition)
        self._active = condition
        if last is not None and now - last < self.cooldown_seconds:
            return None
        self._last_logged[condition] = now
        return condition


class SafetyMonitor:
    def __init__(self, config, detector, save_incident=None, clock=time.monotonic, alert=None,
                 verifier=None):
        self.config = config
        self.detector = detector
        self.required = list(config["required_ppe"])
        self.zone_name = config["restricted_zone"]["name"]
        self.zone_polygon = config["restricted_zone"]["polygon"]
        self.check_mode = str(config["restricted_zone"].get("check_point", "auto")).lower()
        if self.check_mode not in ("auto", "foot", "center"):
            raise ValueError("restricted_zone.check_point must be auto, foot or center")
        inc = config["incidents"]
        self.tracker = IncidentTracker(inc["confirm_frames"], inc["cooldown_seconds"], clock)
        self.save_snapshots = bool(inc["save_snapshots"])
        self.snapshot_dir = project_path(inc["snapshot_dir"])
        self.save_incident = save_incident
        self.alert = alert
        self.verifier = verifier      # optional AI check (ai_verifier.VerificationQueue)
        self.clock = clock
        self._zone_entered_at = None

        tracking = config.get("tracking", {}) or {}
        self.use_tracking = bool(tracking.get("enabled", True))
        self.worker_tracker = WorkerTracker(
            iou_threshold=float(tracking.get("iou_threshold", 0.3)),
            max_missing=int(tracking.get("max_missing_frames", 15)),
        )
        mach = config.get("machinery", {}) or {}
        self.machinery_enabled = bool(mach.get("enabled", True))
        self.machinery_classes = set(mach.get("classes", []))
        self.machinery_conf = float(mach.get("conf", 0.35))
        self.machinery_ratio = float(mach.get("distance_ratio", 0.5))
        self.operator_overlap = float(mach.get("operator_overlap", 0.85))
        self._confirm = inc["confirm_frames"]
        self._cooldown = inc["cooldown_seconds"]
        self._tracks = []
        # Violations seen without a matching person box (e.g. a head-only crop)
        self.orphan_tracker = IncidentTracker(self._confirm, self._cooldown, clock)

    def reset(self):
        """Forget history (used between unrelated still images)."""
        self.tracker.reset()
        self.orphan_tracker.reset()
        self.worker_tracker.reset()
        self._zone_entered_at = None

    # ------------------------------------------------------------------ #
    def analyse(self, frame):
        height, width = frame.shape[:2]
        zone_px = zone_to_pixels(self.zone_polygon, width, height)

        workers, unassigned, detections = self.detector.detect(frame)

        missing_items = set()
        ppe_violators = 0
        for worker in workers:
            point, _ = zone_check_point(worker, self.check_mode, height)
            worker.zone_point = point
            worker.in_zone = point_in_zone(point, zone_px)
            missing = worker.missing_items(self.required)
            if missing:
                ppe_violators += 1
                missing_items.update(missing)

        machines = []
        if self.machinery_enabled:
            machines = [d for d in detections
                        if d.class_name in self.machinery_classes and d.confidence >= self.machinery_conf]
        for worker in workers:
            machine = (nearest_machine(worker.box, machines, self.machinery_ratio, self.operator_overlap)
                       if machines else None)
            worker.near_machinery = machine.class_name if machine else None
        near_count = sum(1 for w in workers if w.near_machinery)

        orphan_missing = unassigned_violations(unassigned, self.required)
        if orphan_missing:
            missing_items.update(orphan_missing)
            ppe_violators = max(ppe_violators, 1)

        workers_in_zone = sum(1 for w in workers if w.in_zone)
        zone_violation = workers_in_zone > 0

        now = self.clock()
        if self.use_tracking:
            # Per-person time in the zone
            self._tracks = self.worker_tracker.update(workers)
            for worker, track in zip(workers, self._tracks):
                if worker.in_zone:
                    if track.zone_since is None:
                        track.zone_since = now
                    worker.seconds_in_zone = now - track.zone_since
                else:
                    track.zone_since = None
                    worker.seconds_in_zone = 0.0
            seconds_in_zone = max((w.seconds_in_zone for w in workers), default=0.0)
        elif zone_violation:
            if self._zone_entered_at is None:
                self._zone_entered_at = now
            seconds_in_zone = now - self._zone_entered_at
        else:
            self._zone_entered_at = None
            seconds_in_zone = 0.0

        score, level = calculate_risk(
            zone_violation=zone_violation,
            ppe_violation=bool(missing_items),
            missing_ppe=missing_items,
            ppe_violators=ppe_violators,
            workers_in_zone=workers_in_zone,
            seconds_in_zone=seconds_in_zone,
            near_machinery=near_count > 0,
        )

        return FrameResult(
            workers=workers,
            zone_polygon=zone_px,
            zone_violation=zone_violation,
            workers_in_zone=workers_in_zone,
            missing_items=missing_items,
            ppe_violators=ppe_violators,
            risk_score=score,
            risk_level=level,
            condition=condition_for(zone_violation, bool(missing_items), near_count > 0),
            detections=detections,
            machines=machines,
            workers_near_machinery=near_count,
            orphan_missing=sorted(set(orphan_missing)),
            seconds_in_zone=seconds_in_zone,
        )

    # ------------------------------------------------------------------ #
    def process(self, frame, source_label="camera", fps=None):
        """Analyse, annotate and (if needed) log. Returns (annotated, result)."""
        result = self.analyse(frame)
        annotated = annotate(frame.copy(), result, self.required, self.zone_name, fps)

        if self.use_tracking:
            events = self._per_worker_events(result)
        else:
            to_log = self.tracker.update(result.condition)
            events = [] if not to_log else [dict(
                incident_type=incident_type_of(to_log),
                machine=next((w.near_machinery for w in result.workers if w.near_machinery), None),
                risk_score=result.risk_score,
                risk_level=result.risk_level,
                missing=sorted(result.missing_items),
                who="Worker",
            )]

        if events and self.save_incident is not None:
            snapshot = (self._save_snapshot(annotated, events[0]["incident_type"])
                        if self.save_snapshots else None)
            for event in events:
                description = f'{event["who"]} {INCIDENT_DESCRIPTIONS[event["incident_type"]]}'
                if event["missing"]:
                    description += " (missing: " + ", ".join(
                        ITEM_LABELS.get(i, i).lower() for i in event["missing"]
                    ) + ")"
                machine = event.get("machine")
                if machine and event["incident_type"] == "MACHINERY_PROXIMITY":
                    description += f" ({machine})"
                elif machine:
                    description += f", near heavy machinery ({machine})"
                try:
                    incident_id = self.save_incident(
                        incident_type=event["incident_type"],
                        risk_score=event["risk_score"],
                        risk_level=event["risk_level"],
                        description=description,
                        worker_count=result.worker_count,
                        ppe_missing=event["missing"] or None,
                        snapshot_path=snapshot,
                        source=source_label,
                    )
                except Exception as error:  # never stop monitoring because of the DB
                    print("Could not save incident:", error)
                    continue
                result.incident_ids.append(incident_id)
                result.incident_id = incident_id
                result.snapshot_path = snapshot
                incident = dict(event, id=incident_id, description=description,
                                snapshot_path=snapshot, source=source_label)
                incident.pop("box", None)
                if self.verifier is not None:
                    # AI checks the worker in the background, then sends the alert
                    self.verifier.submit(frame, event.get("box"), incident)
                elif self.alert is not None:
                    try:
                        self.alert(incident)
                    except Exception as error:
                        print("Alert failed:", error)

        return annotated, result

    def _per_worker_events(self, result):
        """One incident per person per violation, using each person's own history."""
        events = []
        for worker, track in zip(result.workers, self._tracks):
            missing = worker.missing_items(self.required)
            condition = condition_for(worker.in_zone, bool(missing), bool(worker.near_machinery))
            history = track.state.get("incidents")
            if history is None:
                history = track.state["incidents"] = IncidentTracker(
                    self._confirm, self._cooldown, self.clock)
            to_log = history.update(condition)
            if to_log:
                score, level = calculate_risk(
                    zone_violation=worker.in_zone,
                    ppe_violation=bool(missing),
                    missing_ppe=missing,
                    seconds_in_zone=worker.seconds_in_zone,
                    near_machinery=bool(worker.near_machinery),
                )
                events.append(dict(incident_type=incident_type_of(to_log), risk_score=score,
                                   risk_level=level, missing=sorted(missing),
                                   machine=worker.near_machinery, box=worker.box,
                                   who=f"Worker ID {worker.track_id}"))

        orphan_condition = "PPE_VIOLATION" if result.orphan_missing else None
        if self.orphan_tracker.update(orphan_condition):
            score, level = calculate_risk(False, missing_ppe=result.orphan_missing)
            events.append(dict(incident_type="PPE_VIOLATION", risk_score=score, risk_level=level,
                               missing=list(result.orphan_missing), who="Unidentified worker"))
        return events

    def _save_snapshot(self, image, incident_type):
        try:
            self.snapshot_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = self.snapshot_dir / f"{stamp}_{incident_type}.jpg"
            if cv2.imwrite(str(path), image):
                try:
                    return str(path.relative_to(project_path(".")))
                except ValueError:
                    return str(path)
        except Exception as error:
            print("Could not save snapshot:", error)
        return None


# ---------------------------------------------------------------------- #
def _label(img, text, org, color, scale=0.55, thickness=2):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = int(org[0]), int(org[1])
    y = max(y, th + 4)
    x = max(0, min(x, img.shape[1] - tw - 4))
    cv2.rectangle(img, (x, y - th - 4), (x + tw + 4, y + base - 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE,
                max(1, thickness - 1), cv2.LINE_AA)


def annotate(frame, result, required, zone_name="RESTRICTED ZONE", fps=None):
    h, w = frame.shape[:2]
    s = min(max(w / 1000.0, 0.45), 1.5)          # scale text with the frame size
    font, thick = 0.6 * s, max(1, round(2 * s))
    box_thick = max(1, round(2 * s))

    # Restricted zone (semi-transparent fill)
    overlay = frame.copy()
    zone_color = RED if result.zone_violation else ORANGE
    cv2.fillPoly(overlay, [result.zone_polygon], zone_color)
    frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)
    cv2.polylines(frame, [result.zone_polygon], True, zone_color, box_thick)
    zx, zy = result.zone_polygon[:, 0].min(), result.zone_polygon[:, 1].min()
    cv2.putText(frame, zone_name, (int(zx), max(int(zy) - 8, int(20 * s))),
                cv2.FONT_HERSHEY_SIMPLEX, font, zone_color, thick, cv2.LINE_AA)

    # Heavy machinery
    for machine in result.machines:
        mx1, my1, mx2, my2 = map(int, machine.box)
        cv2.rectangle(frame, (mx1, my1), (mx2, my2), PURPLE, box_thick)
        _label(frame, machine.class_name.upper(), (mx1, my1 - 2), PURPLE, 0.45 * s, thick)

    # Workers
    for worker in result.workers:
        x1, y1, x2, y2 = map(int, worker.box)
        missing = worker.missing_items(required)
        unknown = [i for i in required if worker.status(i) == "unknown"]
        if missing or worker.in_zone or worker.near_machinery:
            color = RED
        elif unknown:
            color = YELLOW
        else:
            color = GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)
        point = getattr(worker, "zone_point", None)
        if point is not None:   # the point that is tested against the zone
            cv2.circle(frame, (int(point[0]), int(point[1])), max(3, round(6 * s)), color, -1)
            cv2.circle(frame, (int(point[0]), int(point[1])), max(3, round(6 * s)), WHITE, 1)

        tag = f"ID{worker.track_id}" if worker.track_id is not None else f"W{worker.worker_id}"
        parts = [tag]
        for item in required:
            mark = {"worn": "OK", "missing": "NO", "unknown": "?"}[worker.status(item)]
            parts.append(f"{ITEM_LABELS[item]}:{mark}")
        _label(frame, " ".join(parts), (x1, y1 - 2), color, 0.45 * s, thick)
        if worker.near_machinery:
            machine = next((m for m in result.machines if m.class_name == worker.near_machinery), None)
            if machine is not None:
                wc = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                mc = (int((machine.box[0] + machine.box[2]) / 2), int((machine.box[1] + machine.box[3]) / 2))
                cv2.line(frame, wc, mc, RED, box_thick)
            _label(frame, f"NEAR {worker.near_machinery.upper()}", (x1, y1 + int(22 * s)), RED, 0.45 * s, thick)
        if worker.in_zone:
            zone_text = "IN ZONE"
            if worker.seconds_in_zone >= 1:
                zone_text += f" {worker.seconds_in_zone:.0f}s"
            _label(frame, zone_text, (x1, y2 - 4), RED, 0.45 * s, thick)

    # Status panel
    risk_color = {"HIGH": RED, "MEDIUM": ORANGE, "LOW": GREEN}[result.risk_level]
    lines = [
        (f"Workers detected: {result.worker_count}", WHITE),
        (f"Risk Score: {result.risk_score}/100", risk_color),
        (f"Risk Level: {result.risk_level}", risk_color),
    ]
    base = incident_type_of(result.condition)
    if base == "ZONE_AND_PPE":
        lines.append(("ALERT: NO PPE IN RESTRICTED ZONE", RED))
    elif base == "RESTRICTED_ZONE":
        lines.append(("WARNING: RESTRICTED ZONE", RED))
    elif base == "PPE_VIOLATION":
        missing = ", ".join(ITEM_LABELS[i] for i in sorted(result.missing_items))
        lines.append((f"WARNING: MISSING {missing}", ORANGE))
    if result.workers_near_machinery:
        lines.append(("WARNING: WORKER NEAR MACHINERY", RED))
    if result.condition is None:
        lines.append(("Safety Status: NORMAL", GREEN))
    if fps is not None:
        lines.append((f"FPS: {fps:.1f}", (200, 200, 200)))

    line_h = int(26 * s)
    widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, font, thick)[0][0] for t, _ in lines)
    panel = frame.copy()
    cv2.rectangle(panel, (0, 0), (widest + int(24 * s), line_h * len(lines) + int(16 * s)),
                  (15, 15, 15), -1)
    frame = cv2.addWeighted(panel, 0.75, frame, 0.25, 0)
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (int(12 * s), int(8 * s) + line_h * (i + 1)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, color, thick, cv2.LINE_AA)

    if result.incident_id:
        _label(frame, f"INCIDENT #{result.incident_id} LOGGED", (w - int(300 * s), int(30 * s)),
               RED, font, thick)

    return frame
