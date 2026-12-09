"""
Live hand-off between the monitor and the dashboard.

Why: the monitor (OpenCV window) and the dashboard (Streamlit web page) are
separate programs. Instead of joining them together, the monitor regularly
saves its latest annotated frame and a small status file, and the dashboard
reads them. If either program crashes, the other keeps working.

Files (in detection/live/, git-ignored):
    latest.jpg   - the most recent annotated frame
    latest.json  - workers, risk, warnings, FPS and a timestamp

Writes are atomic (write a temp file, then rename) so the dashboard never
reads a half-written image.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2

from ppe_detector import ITEM_LABELS

LIVE_DIR = Path(__file__).resolve().parent / "live"
FRAME_PATH = LIVE_DIR / "latest.jpg"
STATUS_PATH = LIVE_DIR / "latest.json"


def _atomic_write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as handle:
        handle.write(data)
    try:
        os.replace(tmp, path)          # atomic rename
    except PermissionError:            # Windows: reader has the file open - skip this frame
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def build_status(result, source, fps, required, running=True):
    workers = []
    for worker in result.workers:
        workers.append({
            "id": worker.track_id if worker.track_id is not None else worker.worker_id,
            **{ITEM_LABELS[item].lower(): worker.status(item) for item in required},
            "in_zone": bool(worker.in_zone),
            "seconds_in_zone": round(float(worker.seconds_in_zone), 1),
            "near_machinery": getattr(worker, "near_machinery", None),
        })
    return {
        "running": running,
        "updated": datetime.now().astimezone().isoformat(timespec="seconds"),
        "updated_epoch": time.time(),
        "source": str(source),
        "fps": round(float(fps), 1) if fps else None,
        "worker_count": result.worker_count,
        "workers_in_zone": result.workers_in_zone,
        "missing": sorted(result.missing_items),
        "risk_score": result.risk_score,
        "risk_level": result.risk_level,
        "condition": result.condition,
        "workers": workers,
    }


class LiveWriter:
    def __init__(self, interval_seconds=0.5, max_width=960, directory=LIVE_DIR,
                 clock=time.monotonic):
        self.interval = float(interval_seconds)
        self.max_width = int(max_width)
        self.directory = Path(directory)
        self.frame_path = self.directory / FRAME_PATH.name
        self.status_path = self.directory / STATUS_PATH.name
        self.clock = clock
        self._last = -1e9
        self.directory.mkdir(parents=True, exist_ok=True)

    def update(self, annotated, result, source, fps, required, force=False):
        now = self.clock()
        if not force and now - self._last < self.interval:
            return False
        self._last = now
        image = annotated
        h, w = image.shape[:2]
        if w > self.max_width:
            image = cv2.resize(image, (self.max_width, int(h * self.max_width / w)))
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            _atomic_write(self.frame_path, jpeg.tobytes())
        status = build_status(result, source, fps, required)
        _atomic_write(self.status_path, json.dumps(status).encode("utf-8"))
        return True

    def stop(self):
        """Mark the feed as stopped so the dashboard shows it is offline."""
        try:
            status = json.loads(self.status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            status = {}
        status.update(running=False, updated_epoch=time.time(),
                      updated=datetime.now().astimezone().isoformat(timespec="seconds"))
        _atomic_write(self.status_path, json.dumps(status).encode("utf-8"))


def read_live(directory=LIVE_DIR, stale_after=5.0):
    """Return (status, jpeg_bytes, is_live). Safe to call when nothing exists."""
    directory = Path(directory)
    try:
        status = json.loads((directory / STATUS_PATH.name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None, False
    try:
        frame = (directory / FRAME_PATH.name).read_bytes()
    except OSError:
        frame = None
    age = time.time() - float(status.get("updated_epoch", 0))
    is_live = bool(status.get("running")) and age <= stale_after
    return status, frame, is_live
