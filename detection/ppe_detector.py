"""
PPE detection and per-worker compliance check.

Uses the custom YOLO model trained on the Roboflow
construction-site-safety dataset (25 classes). One forward pass gives
both the workers (class "Person") and their equipment
("Hardhat", "NO-Hardhat", "Safety Vest", "NO-Safety Vest", "Mask", "NO-Mask").

Each PPE box is assigned to the worker whose bounding box contains the
centre of the PPE box. A worker is flagged as missing an item only when
the model positively detects the NO-<item> class; if neither the item nor
its NO- class is seen, the status is "unknown" (for example a helmet
hidden from view), which avoids false alarms.
"""

from dataclasses import dataclass, field

# Dataset class name -> (ppe item, worn?)
PPE_CLASSES = {
    "Hardhat": ("hardhat", True),
    "NO-Hardhat": ("hardhat", False),
    "Safety Vest": ("vest", True),
    "NO-Safety Vest": ("vest", False),
    "Mask": ("mask", True),
    "NO-Mask": ("mask", False),
}

PERSON_CLASS = "Person"

ITEM_LABELS = {"hardhat": "HELMET", "vest": "VEST", "mask": "MASK"}


@dataclass
class Detection:
    class_name: str
    confidence: float
    box: tuple  # (x1, y1, x2, y2) in pixels


@dataclass
class Worker:
    worker_id: int
    box: tuple
    confidence: float
    ppe: dict = field(default_factory=dict)   # item -> "worn" | "missing"
    in_zone: bool = False
    zone_point: tuple = None   # the point that was tested against the zone
    track_id: int = None       # stable ID across frames (set by the tracker)
    seconds_in_zone: float = 0.0
    near_machinery: str = None   # class name of the machine the worker is too close to

    def status(self, item):
        return self.ppe.get(item, "unknown")

    def missing_items(self, required):
        return [item for item in required if self.ppe.get(item) == "missing"]

    @property
    def center_point(self):
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    @property
    def foot_point(self):
        x1, _, x2, y2 = self.box
        return ((x1 + x2) / 2.0, float(y2))


def box_center(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def contains_point(box, point, margin=0.0):
    x1, y1, x2, y2 = box
    px, py = point
    w, h = x2 - x1, y2 - y1
    return (x1 - margin * w) <= px <= (x2 + margin * w) and \
           (y1 - margin * h) <= py <= (y2 + margin * h)


def assign_ppe_to_workers(persons, ppe_items):
    """
    Build Worker objects from person detections and attach PPE.

    persons   : list[Detection] of class Person
    ppe_items : list[Detection] of PPE / NO-PPE classes

    Returns (workers, unassigned) where unassigned are PPE detections that
    did not fall inside any worker box.
    """
    workers = [
        Worker(worker_id=i + 1, box=p.box, confidence=p.confidence)
        for i, p in enumerate(sorted(persons, key=lambda d: d.box[0]))
    ]
    # Per worker, keep the most confident evidence for each item
    best = {w.worker_id: {} for w in workers}
    unassigned = []

    for det in ppe_items:
        if det.class_name not in PPE_CLASSES:
            continue
        item, worn = PPE_CLASSES[det.class_name]
        center = box_center(det.box)

        # Candidate workers: box contains the PPE centre (10 % tolerance,
        # helmets often stick slightly above the person box)
        candidates = [w for w in workers if contains_point(w.box, center, margin=0.10)]
        if not candidates:
            unassigned.append(det)
            continue
        # Smallest containing box = most specific worker when boxes overlap
        owner = min(candidates, key=lambda w: box_area(w.box))

        current = best[owner.worker_id].get(item)
        if current is None or det.confidence > current[1]:
            best[owner.worker_id][item] = (worn, det.confidence)

    for worker in workers:
        for item, (worn, _) in best[worker.worker_id].items():
            worker.ppe[item] = "worn" if worn else "missing"

    return workers, unassigned


def unassigned_violations(unassigned, required):
    """NO-<item> detections with no matching worker (e.g. head-only crops)."""
    items = []
    for det in unassigned:
        item, worn = PPE_CLASSES.get(det.class_name, (None, True))
        if item in required and not worn:
            items.append(item)
    return items


class PPEDetector:
    """Wraps the trained YOLO model."""

    def __init__(self, weights_path, person_conf=0.35, ppe_conf=0.30, imgsz=640):
        from ultralytics import YOLO  # imported here so unit tests need no model

        self.model = YOLO(str(weights_path))
        self.names = self.model.names
        self.person_conf = person_conf
        self.ppe_conf = ppe_conf
        self.imgsz = imgsz

        missing = [c for c in [PERSON_CLASS, *PPE_CLASSES] if c not in self.names.values()]
        if missing:
            raise ValueError(f"Model is missing expected classes: {missing}")

    def detect(self, frame):
        """Return (workers, unassigned_ppe, all_detections) for one BGR frame."""
        min_conf = min(self.person_conf, self.ppe_conf)
        result = self.model(frame, conf=min_conf, imgsz=self.imgsz, verbose=False)[0]

        persons, ppe_items, everything = [], [], []
        for box in result.boxes:
            name = self.names[int(box.cls[0])]
            conf = float(box.conf[0])
            coords = tuple(float(v) for v in box.xyxy[0].tolist())
            det = Detection(name, conf, coords)
            everything.append(det)
            if name == PERSON_CLASS and conf >= self.person_conf:
                persons.append(det)
            elif name in PPE_CLASSES and conf >= self.ppe_conf:
                ppe_items.append(det)

        workers, unassigned = assign_ppe_to_workers(persons, ppe_items)
        return workers, unassigned, everything
