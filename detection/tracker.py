"""
Simple IoU (Intersection-over-Union) worker tracker.

Why: the detector sees each frame independently, so "worker 1" in one frame
is not necessarily "worker 1" in the next. The tracker links boxes across
frames so each person keeps a stable ID. This lets the system:
  * log one incident per person per violation (not one per frame or event),
  * measure how long each person has been inside the restricted zone.

How it works (greedy IoU matching, the idea behind SORT-style trackers):
  1. For every (existing track, new detection) pair compute the IoU of
     their boxes: overlap area / union area (0 = no overlap, 1 = identical).
  2. Repeatedly take the pair with the highest IoU above a threshold and
     link them; each track and each detection is used at most once.
  3. Unmatched detections start new tracks with a new ID.
  4. Tracks that are not matched for `max_missing` frames are deleted.
"""

from dataclasses import dataclass, field


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


@dataclass
class Track:
    track_id: int
    box: tuple
    missing: int = 0                  # frames since last matched
    age: int = 1                      # frames this track has existed
    zone_since: float = None          # time the worker entered the zone
    state: dict = field(default_factory=dict)   # per-person incident state


class WorkerTracker:
    def __init__(self, iou_threshold=0.3, max_missing=15):
        self.iou_threshold = iou_threshold
        self.max_missing = max_missing
        self.reset()

    def reset(self):
        self.tracks = {}
        self._next_id = 1

    def update(self, workers):
        """Give every worker a `track_id` and return the matching Track objects."""
        pairs = []
        for tid, track in self.tracks.items():
            for index, worker in enumerate(workers):
                overlap = iou(track.box, worker.box)
                if overlap >= self.iou_threshold:
                    pairs.append((overlap, tid, index))
        pairs.sort(reverse=True)

        used_tracks, used_workers, matched = set(), set(), {}
        for _, tid, index in pairs:
            if tid in used_tracks or index in used_workers:
                continue
            used_tracks.add(tid)
            used_workers.add(index)
            matched[index] = tid

        for index, worker in enumerate(workers):
            if index in matched:
                track = self.tracks[matched[index]]
                track.box, track.missing = worker.box, 0
                track.age += 1
            else:
                track = Track(self._next_id, worker.box)
                self.tracks[track.track_id] = track
                self._next_id += 1
            worker.track_id = track.track_id

        # Tracks not seen this frame get older; long-lost ones are removed
        seen = {worker.track_id for worker in workers}
        for tid in list(self.tracks):
            if tid in seen:
                continue
            self.tracks[tid].missing += 1
            if self.tracks[tid].missing > self.max_missing:
                del self.tracks[tid]

        return [self.tracks[w.track_id] for w in workers]
