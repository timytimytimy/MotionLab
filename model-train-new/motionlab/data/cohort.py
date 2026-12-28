"""Predeclared physical subjects for training and clean, disjoint evaluation.

No teacher labels are required to introduce a new RL subject. All dimensions
are ratios relative to the same 354-channel model. Widths are in millimetres.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape


def original():
    return [
        (Shape(), list(range(230, 431, 20))),
        (Shape(1.04, 0.98, 0.90), [310, 350]),
        (Shape(0.96, 1.02, 1.10), [270, 310, 350]),
    ]


def historical():
    return [
        (Shape(), list(range(245, 426, 20))),
        (Shape(1.02, 0.99, 0.95), [270, 310, 350, 285, 345]),
        (Shape(0.98, 1.01, 1.05), [270, 310, 350, 285, 345]),
    ]


BANDS = ((0.04, 0.02, 0.10), (0.08, 0.06, 0.15), (0.12, 0.10, 0.20))


def latin(n, seed, band=0):
    """One draw per stratum for each independently permuted dimension."""
    rng = np.random.default_rng(seed)
    x = np.array([(rng.permutation(n) + rng.random(n)) / n for _ in range(3)]).T
    delta = (2 * x - 1) * np.array(BANDS[band])
    if band:
        # Put one component in the new shell while varying the others
        # independently. Preserve the sign and balance across the three axes.
        for i in range(n):
            j = i % 3
            a, b = BANDS[band - 1][j], BANDS[band][j]
            delta[i, j] = np.copysign(rng.uniform(a + 0.0001, b), delta[i, j])
    ratios = 1 + delta
    return [Shape(*map(float, row)) for row in ratios.round(4)]


def extra():
    # Include the single-segment contrasts. The three supervised physiques
    # varied only along a single line, with opposite femur and lumbar changes.
    contrasts = [
        Shape(*map(float, row))
        for row in np.round(
            1
            + np.vstack(
                [np.diag([0.024, 0.012, 0.06]), -np.diag([0.024, 0.012, 0.06])]
            ),
            4,
        )
    ]
    shapes = contrasts + latin(24, 312051)
    return stances(shapes)


def stances(shapes):
    return [
        (
            s,
            [
                230 + i % 4 * 10,
                270,
                280 + 10 * (i % 2),
                300 + 10 * (i % 2),
                320 + 10 * (i % 2),
                350,
                360 + 10 * (i % 3),
                390 + i % 5 * 10,
            ],
        )
        for i, s in enumerate(shapes)
    ]


def shell(band):
    if band not in (1, 2):
        raise ValueError("Unknown band")
    n = 32 if band == 1 else 64
    # The first six are the univariate extreme probes.
    axes = np.diag(BANDS[band])
    probes = [
        Shape(*map(float, row)) for row in (1 + np.vstack([axes, -axes])).round(4)
    ]
    return stances(probes + latin(n - 6, 312060 + band, band))


def validation():
    return [(s, [260, 310, 350, 400]) for s in latin(4, 312052)]


def blind():
    novel = [237, 257, 277, 297, 317, 337, 357, 377]
    return [(Shape(), novel)] + [
        (s, [270, 310, 350] + [novel[(j + i) % len(novel)] for j in (0, 3, 6)])
        for i, s in enumerate(latin(12, 312053))
    ]


def labels(groups):
    return [key(w, s) for s, ww in groups for w in ww]


def partitions():
    groups = {
        "anchor": original(),
        "additional": extra(),
        "broad": shell(1),
        "extreme": shell(2),
        "dev": validation(),
        "historical": historical(),
        "blind": blind(),
        "blind_broad": [
            (s, [270, 310, 350, 277, 317, 357]) for s in latin(6, 312071, 1)
        ],
        "blind_extreme": [
            (s, [270, 310, 350, 277, 317, 357]) for s in latin(6, 312072, 2)
        ],
    }
    seen = set()
    bodies = set()
    for name, pack in groups.items():
        cells = labels(pack)
        if len(set(cells)) != len(cells) or seen.intersection(cells):
            raise ValueError(f"Overlapping {name} conditions")
        seen.update(cells)
        new = [s for s, _ in pack if s != Shape()]
        if bodies.intersection(new) or len(new) != len(set(new)):
            raise ValueError("Held-out shapes must be disjoint")
        bodies.update(new)
    return groups


def training(teacher, count, *, excluded=()):
    g = partitions()
    if len(teacher) != len(set(teacher)) or not set(labels(g["anchor"])).issubset(
        teacher
    ):
        raise ValueError("Expected the original 16 supervised conditions")
    if count < 16 or count > 1024 or count % 8:
        raise ValueError("Use 16 anchors plus zero or more eight-stance subjects")
    selected = (
        g["anchor"] + (g["additional"] + g["broad"] + g["extreme"])[: (count - 16) // 8]
    )
    if not set(teacher).issubset(labels(selected)):
        raise ValueError("Supervised data outside the declared training split")
    if excluded:
        blocked = set(excluded)
        if (
            len(blocked) != len(excluded)
            or not blocked.issubset(labels(selected))
            or blocked.intersection(teacher)
        ):
            raise ValueError("Exclusion must be a unique unsupervised training case")
        selected = [
            (s, [w for w in ww if key(w, s) not in blocked]) for s, ww in selected
        ]
        selected = [(s, ww) for s, ww in selected if ww]
    return selected


def evaluation(split, trained):
    if split not in (
        "anchor",
        "dev",
        "historical",
        "blind",
        "blind_broad",
        "blind_extreme",
    ):
        raise ValueError("Not an evaluation split")
    cases = partitions()[split]
    if split != "anchor" and set(labels(cases)).intersection(trained):
        raise ValueError("Cannot evaluate a held-out case used in training")
    return cases


def manifest():
    rows = []
    for group, pack in partitions().items():
        for s, ww in pack:
            for w in ww:
                rows.append(
                    {
                        "split": group,
                        "case": key(w, s),
                        "heel_mm": w,
                        "femur": s.femur,
                        "tibia": s.tibia,
                        "lumbar": s.lumbar,
                    }
                )
    return rows


def digest():
    return hashlib.sha256(json.dumps(manifest(), sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    from motionlab.data.artifacts import write_csv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    write_csv(opt.output, manifest())
    print(digest(), {k: len(labels(v)) for k, v in partitions().items()})
