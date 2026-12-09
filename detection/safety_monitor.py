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

# BGR colours
GREEN = (0, 200, 0)
RED = (0, 0, 255)
ORANGE = (0, 165, 255)
YELLOW = (0, 215, 255)
WHITE = (255, 255, 255)

INCIDENT_DESCRIPTIONS = {
    "RESTRICTED_ZONE": "Worker detected in restricted zone",
    "PPE_VIOLATION": "Worker missing required PPE",
    "ZONE_AND_PPE": "Worker without required PPE inside restricted zone",
}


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

    @property
    def worker_count(self):
        return len(self.workers)


def zone_to_pixels(polygon, width, height):
    return np.array(
        [[int(x * width), int(y * height)] for x, y in polygon], dtype=np.int32
    )


def point_in_zone(point, zone_pixels):
    return cv2.pointPolygonTest(zone_pixels, (float(point[0]), float(point[1])), False) >= 0


def condition_for(zone_violation, ppe_violation):
    if zone_violation and ppe_violation:
        return "ZONE_AND_PPE"
    if zone_violation:
        return "RESTRICTED_ZONE"
    if ppe_violation:
        return "PPE_VIOLATION"
    return None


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
    def __init__(self, config, detector, save_incident=None, clock=time.monotonic):
        self.config = config
        self.detector = detector
        self.required = list(config["required_ppe"])
        self.zone_name = config["restricted_zone"]["name"]
        self.zone_polygon = config["restricted_zone"]["polygon"]
        inc = config["incidents"]
        self.tracker = IncidentTracker(inc["confirm_frames"], inc["cooldown_seconds"], clock)
        self.save_snapshots = bool(inc["save_snapshots"])
        self.snapshot_dir = project_path(inc["snapshot_dir"])
        self.save_incident = save_incident
        self.clock = clock
        self._zone_entered_at = None

    def reset(self):
        """Forget history (used between unrelated still images)."""
        self.tracker.reset()
        self._zone_entered_at = None

    # ------------------------------------------------------------------ #
    def analyse(self, frame):
        height, width = frame.shape[:2]
        zone_px = zone_to_pixels(self.zone_polygon, width, height)

        workers, unassigned, detections = self.detector.detect(frame)

        missing_items = set()
        ppe_violators = 0
        for worker in workers:
            worker.in_zone = point_in_zone(worker.foot_point, zone_px)
            missing = worker.missing_items(self.required)
            if missing:
                ppe_violators += 1
                missing_items.update(missing)

        orphan_missing = unassigned_violations(unassigned, self.required)
        if orphan_missing:
            missing_items.update(orphan_missing)
            ppe_violators = max(ppe_violators, 1)

        workers_in_zone = sum(1 for w in workers if w.in_zone)
        zone_violation = workers_in_zone > 0

        now = self.clock()
        if zone_violation:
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
            condition=condition_for(zone_violation, bool(missing_items)),
            detections=detections,
        )

    # ------------------------------------------------------------------ #
    def process(self, frame, source_label="camera", fps=None):
        """Analyse, annotate and (if needed) log. Returns (annotated, result)."""
        result = self.analyse(frame)
        annotated = annotate(frame.copy(), result, self.required, self.zone_name, fps)

        to_log = self.tracker.update(result.condition)
        if to_log and self.save_incident is not None:
            snapshot = self._save_snapshot(annotated, to_log) if self.save_snapshots else None
            description = INCIDENT_DESCRIPTIONS[to_log]
            if result.missing_items:
                description += " (missing: " + ", ".join(
                    ITEM_LABELS.get(i, i).lower() for i in sorted(result.missing_items)
                ) + ")"
            try:
                result.incident_id = self.save_incident(
                    incident_type=to_log,
                    risk_score=result.risk_score,
                    risk_level=result.risk_level,
                    description=description,
                    worker_count=result.worker_count,
                    ppe_missing=sorted(result.missing_items) or None,
                    snapshot_path=snapshot,
                    source=source_label,
                )
                result.snapshot_path = snapshot
            except Exception as error:  # never stop monitoring because of the DB
                print("Could not save incident:", error)

        return annotated, result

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

    # Workers
    for worker in result.workers:
        x1, y1, x2, y2 = map(int, worker.box)
        missing = worker.missing_items(required)
        unknown = [i for i in required if worker.status(i) == "unknown"]
        if missing or worker.in_zone:
            color = RED
        elif unknown:
            color = YELLOW
        else:
            color = GREEN
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, box_thick)

        parts = [f"W{worker.worker_id}"]
        for item in required:
            mark = {"worn": "OK", "missing": "NO", "unknown": "?"}[worker.status(item)]
            parts.append(f"{ITEM_LABELS[item]}:{mark}")
        _label(frame, " ".join(parts), (x1, y1 - 2), color, 0.45 * s, thick)
        if worker.in_zone:
            _label(frame, "IN ZONE", (x1, y2 - 4), RED, 0.45 * s, thick)

    # Status panel
    risk_color = {"HIGH": RED, "MEDIUM": ORANGE, "LOW": GREEN}[result.risk_level]
    lines = [
        (f"Workers detected: {result.worker_count}", WHITE),
        (f"Risk Score: {result.risk_score}/100", risk_color),
        (f"Risk Level: {result.risk_level}", risk_color),
    ]
    if result.condition == "ZONE_AND_PPE":
        lines.append(("ALERT: NO PPE IN RESTRICTED ZONE", RED))
    elif result.condition == "RESTRICTED_ZONE":
        lines.append(("WARNING: RESTRICTED ZONE", RED))
    elif result.condition == "PPE_VIOLATION":
        missing = ", ".join(ITEM_LABELS[i] for i in sorted(result.missing_items))
        lines.append((f"WARNING: MISSING {missing}", ORANGE))
    else:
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
