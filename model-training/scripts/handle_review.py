"""Check frozen crossovers and render the fixed versus forward contact responses."""

import csv
import sys
from pathlib import Path

import numpy as np


def load(folder, tag):
    with (folder / (tag + ".csv")).open() as f:
        return list(csv.DictReader(f))


def review(fixed, live):
    modes = ["host", "raw", "no_rotor", "both", "host_cross", "both_cross"]
    labels = [
        "Host",
        "Raw tensor",
        "No armature",
        "Both changes",
        "Host × both ref.",
        "Both × host ref.",
    ]
    for size in (29, 30, 40, 48):
        rows = load(fixed, f"fixed_{size}")
        if len(rows) != 36:
            raise ValueError("coverage")
        for dt in (1, 0.5, 0.25):
            for phase in ("peak", "late"):
                group = {
                    r["mode"]: r
                    for r in rows
                    if float(r["ms"]) == dt
                    and r["when"] == phase
                    and int(r["mm"]) == size
                }
                if set(group) != set(modes):
                    raise ValueError("missing")
                for k in ("depth_mm", "contacts", "t_ms"):
                    if len({r[k] for r in group.values()}) != 1:
                        raise ValueError("geometry")
                for m, ref in [("host_cross", "both"), ("both_cross", "host")]:
                    for k in ("normal_N", "net_N", "max_R"):
                        np.testing.assert_allclose(
                            float(group[m][k]), float(group[ref][k]), rtol=0, atol=1e-8
                        )
                if dt == 0.25 and size == 29 and phase == "peak":
                    source = group
    data = load(live, "dynamic_0.25")
    a = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="950" height="490"><rect width="100%" height="100%" fill="#102038"/><g fill="#eaf3ff" font-family="DejaVu Sans,sans-serif">'
    ]

    def label(x, y, s, size=16):
        a.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')

    label(30, 40, "Hand inertia and native contact   /   fixed 29 mm shaft", 24)
    label(
        30,
        72,
        "Right hand   ·   0.25 ms integration   ·   identical initial pose and controls",
    )
    label(208, 120, "Frozen pose  /  normal sum (N)")
    label(580, 120, "Forward  /  peak overlap (mm)")
    for i, (mode, title) in enumerate(zip(modes, labels, strict=True)):
        y = 160 + 43 * i
        label(30, y, title)
        peak = max(float(r["peak_mm"]) for r in data if r["mode"] == mode)
        for x, value, scale, c in [
            (208, float(source[mode]["normal_N"]), 4, "#47cfc5"),
            (580, peak, 72, "#f3b166"),
        ]:
            w = value * scale
            a.append(
                f'<rect x="{x}" y="{y - 16}" width="{w}" height="19" rx="3" fill="{c}"/>'
            )
            label(x + w + 8, y, f"{value:.2f}")
    label(
        30,
        430,
        "Crossovers replace only the contact reference. These are diagnostic models.",
        15,
    )
    label(
        30,
        458,
        "Surface overlap is not bone penetration. Summed contact normals are not grip strength.",
        15,
    )
    return "".join(a) + "</g></svg>"


if __name__ == "__main__":
    print(review(*map(Path, sys.argv[1:])))
