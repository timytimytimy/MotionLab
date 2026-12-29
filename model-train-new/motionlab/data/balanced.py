"""Measured-depth quotas. Retries keep the same body, split and acceptance level."""

from .reference_plan import design, footprint, partition

GRADES = ("shallow", "partial", "parallel", "below", "contact")
SPLITS = ("train", "train", "development", "train", "test")
# Each cohort is used twice at different grades. In the pilot the two contact
# subjects are also sampled at a non-contact depth to expose condition effects.
SECOND = (1, 4, 3, 2, 0)


def quota(slot):
    if slot < 0:
        raise ValueError("Negative slot")
    block, i = divmod(slot, 25)
    q, grade = divmod(i, 5)
    split = SPLITS[q]
    occurrence = block * SPLITS.count(split) + SPLITS[:q].count(split)
    cohort, repeat = divmod(occurrence, 2)
    row = SECOND[grade] if repeat else grade
    subject = 5 * (3 * cohort + SPLITS.index(split) // 2) + row
    return split, GRADES[grade], subject


def body(cfg, subject):
    cohort, row = divmod(subject, 5)
    lo, hi = cfg["shape_bounds"]
    if cohort == 0 and "pilot_bodies" in cfg:
        x = cfg["pilot_bodies"][row]
        if len(x) != 3 or any(not lo <= v <= hi for v in x):
            raise ValueError("Invalid pilot body")
        return x
    z = design([cfg["seed"], 80, cohort], row, 5, 3)
    return (lo + (hi - lo) * z).round(5).tolist()


def balanced(cfg, slot, attempt):
    if attempt < 0 or cfg["version"] != 1:
        raise ValueError("Invalid sampling plan")
    split, grade, subject = quota(slot)
    shape = body(cfg, subject)
    group, row = divmod(slot, 5)
    u = design([cfg["seed"], 81, group, attempt], row, 5, 9)
    # Search Web controls, never round a measured depth into the requested bin.
    depth, spread, shin = {
        "shallow": (28, 8, 16),
        "partial": (55, 12, 24),
        "parallel": (82, 9, 33),
        "below": (99, 12, 34),
        "contact": (116, 6, 40),
    }[grade]
    deep = grade in ("parallel", "below", "contact")
    window = (250, 550, 5, 45)
    if deep and attempt % 4 != 3:
        window = (400, 510, 19, 34)
    width, toe = footprint(cfg, split, u[0], u[1], window)
    arm = ("reach", "chest", "down")[(attempt + (0 if deep else group + row)) % 3]
    case = dict(
        slot=slot,
        subject=subject,
        shape=shape,
        split=split,
        requested=grade,
        attempt=attempt,
        measured_grade=grade,
        width=width,
        toe=toe,
        arms=arm,
        depth=round(depth + spread * (u[2] - 0.5), 2),
        shin=round(shin + 4 * (u[3] - 0.5), 2),
        rise=round(3.5 * u[7], 2),
        clock_cs=[
            4 * round(40 + 18 * u[4]),
            4 * round(3 + 10 * u[5]),
            4 * round(40 + 18 * u[6]),
        ],
        seek_contact=grade == "contact",
    )
    # The first pilot includes nearby variants of the two reviewed contacts.
    # These are coverage checks, not unbiased samples of all morphologies.
    if grade == "contact" and not attempt and subject < 5 and "pilot_bodies" in cfg:
        anchors = [a for a in cfg["reviewed"] if a.get("seek_contact")]
        if len(anchors) != 2:
            raise ValueError("Two reviewed contact poses required for the pilot")
        a = anchors[1 if subject == 0 else 0]
        case.update({k: a[k] for k in ("width", "toe", "depth", "shin")}, rise=2.5)
        if partition(cfg, case["width"], case["toe"]) != split:
            raise ValueError("Pilot footprint outside training split")
    return case
