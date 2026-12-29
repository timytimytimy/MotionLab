"""Deterministic stratified sampling. No reference to any learned policy."""

from functools import lru_cache
import numpy as np

PARTITIONS = ("train",) * 6 + ("development",) * 2 + ("test",) * 2


def design(seed, row, size, columns):
    """One jittered Latin hypercube row. Appending groups never reorders old draws."""
    g = np.random.default_rng(seed)
    bins = np.array([g.permutation(size)[row] for _ in range(columns)])
    return (bins + np.random.default_rng([*seed, row]).random(columns)) / size


def band(width, toe):
    """Group nearby footprints into the same 25 mm by 5 degree cell."""
    return ((width - 250) // 25, (toe - 5) // 5)


def partition(cfg, width, toe):
    key = band(width, toe)
    if key in {band(r["width"], r["toe"]) for r in cfg["reviewed"]}:
        return "train"
    return PARTITIONS[int((key[0] * 7 + key[1] * 3 + 2) % 10)]


def subject(cfg, person):
    extra = person - len(cfg["reviewed"])
    if extra < 0:
        return cfg["reviewed"][person]["shape"]
    group, row = divmod(extra, 10)
    u = design([cfg["seed"], 10, group], row, 10, 3)
    low, high = cfg["shape_bounds"]
    return (low + (high - low) * u).round(5).tolist()


def footprint(cfg, split, u, v, window):
    wlo, whi, tlo, thi = window
    wlo = max(wlo, cfg["heel_mm"][0])
    whi = min(whi, cfg["heel_mm"][1])
    tlo = max(tlo, cfg["toe_deg"][0])
    thi = min(thi, cfg["toe_deg"][1])
    options = footprint_choices(
        tuple(sorted({band(c["width"], c["toe"]) for c in cfg["reviewed"]})),
        split,
        wlo,
        whi,
        tlo,
        thi,
    )
    if not options:
        raise ValueError("No candidate stance in this split")
    # Sample first across the width bins and then their available rotations.
    w, angles = options[min(len(options) - 1, int(u * len(options)))]
    return w, angles[min(len(angles) - 1, int(v * len(angles)))]


@lru_cache(maxsize=64)
def footprint_choices(reserved, split, wlo, whi, tlo, thi):
    cfg = {"reviewed": [dict(width=250 + 25 * w, toe=5 + 5 * t) for w, t in reserved]}
    result = []
    for w in range(wlo, whi + 1):
        a = [t for t in range(tlo, thi + 1) if partition(cfg, w, t) == split]
        if a:
            result.append((w, a))
    return result


def proposal(cfg, slot, attempt):
    """Three techniques per body. Retry the same identity, never switch partitions."""
    person, task = divmod(slot, 3)
    block, index = divmod(person, 10)
    seed = cfg["seed"]
    split = PARTITIONS[index]
    if slot < 0 or attempt < 0 or len(cfg["reviewed"]) > 6 or cfg["version"] != 1:
        raise ValueError("Invalid sampling plan")
    common = dict(
        slot=slot,
        attempt=attempt,
        subject=person,
        split=split,
        shape=subject(cfg, person),
    )
    want = ("deep", "medium" if person % 2 == 0 else "shallow", "variable")[task]
    if person < len(cfg["reviewed"]) and task == 0 and attempt == 0:
        return dict(
            **common,
            requested=want,
            arms="reach",
            clock_cs=[184, 32, 184],
            rise=2.5,
            **{k: v for k, v in cfg["reviewed"][person].items() if k != "shape"},
        )
    u = design([seed, 20, block, task, attempt], index, 10, 9)
    broad = (250, 550, 5, 45)
    deep = (400, 510, 19, 33)
    common_window = (285, 485, 9, 32)
    if task == 0:
        window = deep
        # Try the most flexed style first. On rejection, search alternate
        # techniques at the same morphology, reporting achieved depth separately.
        target = (109, 39) if attempt < 2 else ((92, 32) if attempt < 5 else (73, 28))
        arm = "reach"
    elif task == 1:
        window = broad if not attempt else common_window
        target = (54, 24) if want == "medium" else (29, 16)
        arm = ("down", "chest", "reach")[(person + attempt) % 3]
    else:
        window = broad if not attempt else (deep if attempt < 4 else common_window)
        target = (82, 32) if attempt < 4 else (62, 25)
        arm = ("chest", "down", "reach")[(index + attempt // 2) % 3]
    width, toe = footprint(cfg, split, *u[:2], window)
    depth, shin = target
    # Independent clocks in 40 ms units, excluding the final 600 ms stand.
    down, up = (1.0, 0.8) if attempt == 0 and task == 1 else (1.65, 1.56)
    clock = [
        4 * round((down + (3.0 - down) * u[4]) * 25),
        4 * round(25 * u[5]),
        4 * round((up + (2.5 - up) * u[6]) * 25),
    ]
    return dict(
        **common,
        requested=want,
        width=width,
        toe=toe,
        arms=arm,
        clock_cs=clock,
        depth=round(depth + 14 * (u[2] - 0.5), 2),
        shin=round(shin + 6 * (u[3] - 0.5), 2),
        rise=round(3.5 * u[7], 2),
        seek_contact=(target[0] > 100),
    )
