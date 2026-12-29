"""Disjoint training, diagnostic, development and final conditions for deep transfer."""

import numpy as np

from motionlab.body.subjects import Shape
from motionlab.data.cohort import latin, labels


def strata(count, seed, scale, widths, band=0):
    return [
        (Shape(*np.round(1 + scale * (np.asarray(s.values()) - 1), 5)), list(widths))
        for s in latin(count, seed, band)
    ]


def groups(name, anchor=450):
    def offsets(choices):
        return [anchor + w for w in choices]

    if name == "axes":
        # The same neutral pose alone is not an independent training subject.
        return [(Shape(), offsets([-60, -40, -25, -12, 12, 25, 40, 60]))] + [
            (Shape(*q), [anchor])
            for scales in ([0.012, 0.008, 0.03], [0.026, 0.015, 0.06])
            for q in (1 + np.vstack([np.diag(scales), -np.diag(scales)])).round(5)
        ]
    if name == "one":
        return [(Shape(), offsets([-20, -10, -6, -2, 2, 6, 10, 20]))] + [
            (Shape(*q), [anchor])
            for scales in ([0.004, 0.004, 0.01], [0.010, 0.010, 0.025])
            for q in (1 + np.vstack([np.diag(scales), -np.diag(scales)])).round(5)
        ]
    if name == "local":
        return [(Shape(), offsets([-8, -4, 4, 8]))] + [
            (Shape(*q), [anchor])
            for scales in ([0.003, 0.003, 0.007], [0.006, 0.005, 0.014])
            for q in (1 + np.vstack([np.diag(scales), -np.diag(scales)])).round(5)
        ]
    if name in ("lower", "upper"):
        side = -1 if name == "lower" else 1
        centre = anchor + side * 25
        return (
            [(Shape(), [centre + k for k in [-12, -8, -4, 4, 8, 12]])]
            + [(s, [centre]) for s, _ in groups("local", anchor) if s != Shape()]
            + strata(5, 65160 + side, 0.16, [centre - 4, centre + 4])
        )
    if name == "rollin":
        # Every body has one stance per training technique. Reserve complete
        # bodies, not neighbouring frames, for the development and blind folds.
        roster = strata(24, 69403, 0.16, offsets([-25, 0, 25]))
        return [
            (shape, [w + (-4, 0, 4)[(i + style) % 3] for style, w in enumerate(widths)])
            for i, (shape, widths) in enumerate(roster)
        ]
    if name == "extended":
        # Independent Latin hypercubes. Keep the legacy partition unchanged.
        ranges = (0.16, 0.32, 0.55, 1.0)
        rows = []
        for b, scale in enumerate(ranges):
            band = strata(16, 74033 + b, scale, offsets([-25, 0, 25]))
            for i, (s, ws) in enumerate(band):
                rows.append(
                    (
                        s,
                        [
                            w + (-5, 0, 5)[(i + b + side) % 3]
                            for side, w in enumerate(ws)
                        ],
                    )
                )
        return rows
    if name == "pilot":
        return strata(10, 65113, 0.16, offsets([-4, 0, 4]))
    if name == "blend":
        return strata(6, 65224, 0.16, offsets([-5, 0, 5]))
    # Hold the original 80 development and 134 blind rows fixed. Reuse the
    # six development and ten blind non-standard bodies at the two additional
    # stance regions. Report these panels separately from the originals.
    if name in ("wings", "span"):
        name0 = "blend" if name == "wings" else "interior"
        return [
            (s, offsets([-30, -25, -20, 20, 25, 30])) for s, _ in groups(name0, anchor)
        ]
    if name == "interior":
        return strata(10, 65335, 0.16, offsets([-3, 0, 3]))
    if name == "mixed":
        return strata(12, 65111, 0.5, offsets([-25, 0, 25]))
    if name == "full":
        return strata(16, 65112, 1.0, offsets([-45, -15, 15, 45]))
    if name == "dev":
        return [(Shape(), offsets([-35, -16, -5, 5, 16, 35]))] + strata(
            6, 65222, 0.5, offsets([-18, 0, 18])
        )
    if name == "far":
        return strata(6, 65223, 1.0, offsets([-50, 0, 50]))
    if name == "test":
        return (
            [(Shape(), offsets([-73, -52, -31, -9, 9, 31, 52, 73]))]
            + strata(6, 65331, 0.5, offsets([-32, -10, 0, 10, 32]))
            + strata(6, 65332, 1.0, offsets([-32, -10, 0, 10, 32]))
        )
    if name == "outside":
        return sum(
            (strata(6, 65332 + i, 1.0, offsets([-32, 0, 32]), i) for i in (1, 2)), []
        )
    raise ValueError(name)


def partition(anchor=450):
    data = {
        k: labels(groups(k, anchor))
        for k in ("axes", "mixed", "full", "dev", "far", "test", "outside")
    }
    flattened = sum(data.values(), [])
    if len(set(flattened)) != len(flattened):
        raise ValueError("Overlapping motion conditions")
    return data


TRAIN = ("local", "pilot", "axes", "mixed", "full", "lower", "upper", "rollin")
CHECK = ("one", "blend", "dev", "far", "wings")
BLIND = ("interior", "test", "outside", "span")


def protocol(anchor=450):
    data = partition(anchor)
    data.update(
        {
            name: labels(groups(name, anchor))
            for name in (*TRAIN, *CHECK, *BLIND)
            if name not in data
        }
    )
    keys = sum(data.values(), [])
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate extension condition")

    def shapes(names):
        return {
            shape for n in names for shape, _ in groups(n, anchor) if shape != Shape()
        }

    if shapes(TRAIN) & shapes(CHECK + BLIND) or shapes(CHECK) & shapes(BLIND):
        raise ValueError("Repeated nonstandard body across partitions")
    return data


def correction_roster(anchor=450):
    """Additional training subjects cannot replace or intersect a published fold."""
    base = protocol(anchor)
    proposed = groups("extended", anchor)
    extra = labels(proposed)
    old = {shape for n in base for shape, _ in groups(n, anchor)}
    novel = {shape for shape, _ in proposed}
    if (
        len(novel) != len(proposed)
        or old & novel
        or len(set(extra)) != len(extra)
        or set(extra) & set(sum(base.values(), []))
    ):
        raise ValueError("Repeated body or case in expansion")
    return dict(rollin=base["rollin"], extended=extra)
