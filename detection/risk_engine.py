"""
Multi-factor risk assessment.

calculate_risk() keeps its original signature and return value
(risk_score, risk_level), so older code such as
calculate_risk(zone_violation=True, ppe_violation=False) still works.

Score components (capped at 100):
    Restricted-zone entry ............................ 70
    Missing hard hat ................................. 40
    Missing safety vest .............................. 25
    Missing mask ..................................... 10
    PPE violation with no item given ................. 40
    Each extra worker with a PPE violation ........... +10 (max +20)
    Each extra worker inside the zone ................ +5  (max +15)
    Zone occupied for 10 s or more ................... +10
    Worker close to heavy machinery .................. 40

Levels:  score >= 70 HIGH,  >= 40 MEDIUM,  otherwise LOW.
"""

ZONE_POINTS = 70
PPE_POINTS = {"hardhat": 40, "vest": 25, "mask": 10}
GENERIC_PPE_POINTS = 40
EXTRA_PPE_WORKER_POINTS, EXTRA_PPE_WORKER_CAP = 10, 20
EXTRA_ZONE_WORKER_POINTS, EXTRA_ZONE_WORKER_CAP = 5, 15
DWELL_SECONDS, DWELL_POINTS = 10.0, 10
MACHINERY_POINTS = 40

HIGH_THRESHOLD = 70
MEDIUM_THRESHOLD = 40


def classify_risk(risk_score):
    if risk_score >= HIGH_THRESHOLD:
        return "HIGH"
    if risk_score >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def calculate_risk(
    zone_violation,
    ppe_violation=False,
    missing_ppe=None,
    ppe_violators=None,
    workers_in_zone=None,
    seconds_in_zone=0.0,
    near_machinery=False,
):
    """
    zone_violation  : bool, someone is inside the restricted zone
    ppe_violation   : bool, someone is missing required PPE
    missing_ppe     : iterable of missing items, e.g. ["hardhat", "vest"]
    ppe_violators   : number of workers with a PPE violation
    workers_in_zone : number of workers inside the restricted zone
    seconds_in_zone : how long the zone has been continuously occupied
    near_machinery  : a worker is too close to an excavator, truck, loader, etc.
    """
    risk_score = 0

    if zone_violation:
        risk_score += ZONE_POINTS
        if workers_in_zone and workers_in_zone > 1:
            risk_score += min(
                (workers_in_zone - 1) * EXTRA_ZONE_WORKER_POINTS,
                EXTRA_ZONE_WORKER_CAP,
            )
        if seconds_in_zone >= DWELL_SECONDS:
            risk_score += DWELL_POINTS

    missing = set(missing_ppe or [])
    if missing:
        risk_score += sum(PPE_POINTS.get(item, GENERIC_PPE_POINTS) for item in missing)
    elif ppe_violation:
        risk_score += GENERIC_PPE_POINTS

    if (missing or ppe_violation) and ppe_violators and ppe_violators > 1:
        risk_score += min(
            (ppe_violators - 1) * EXTRA_PPE_WORKER_POINTS,
            EXTRA_PPE_WORKER_CAP,
        )

    if near_machinery:
        risk_score += MACHINERY_POINTS

    risk_score = min(risk_score, 100)
    return risk_score, classify_risk(risk_score)


if __name__ == "__main__":
    examples = [
        ("No violation", dict(zone_violation=False)),
        ("Zone only", dict(zone_violation=True)),
        ("No helmet", dict(zone_violation=False, missing_ppe=["hardhat"])),
        ("No vest", dict(zone_violation=False, missing_ppe=["vest"])),
        ("No helmet + vest", dict(zone_violation=False, missing_ppe=["hardhat", "vest"])),
        ("Zone + no helmet", dict(zone_violation=True, missing_ppe=["hardhat"])),
        ("Near machinery", dict(zone_violation=False, near_machinery=True)),
        ("Machinery + no helmet", dict(zone_violation=False, near_machinery=True, missing_ppe=["hardhat"])),
    ]
    for label, kwargs in examples:
        score, level = calculate_risk(**kwargs)
        print(f"{label:<20} score={score:>3}  level={level}")
