"""Cross-check geometry and static bounds before plotting aggregate results."""

import csv
import sys
from pathlib import Path

import numpy as np


def verify(src, prior):
    def read(root, key):
        with (root / (key + ".csv")).open() as f:
            return list(csv.DictReader(f))

    frames = [240, 654, 1080, 1496, 1911]

    def series(root, key, field, where=None):
        rows = [
            r
            for r in read(root, key)
            if all(r[x] == v for x, v in (where or {}).items())
        ]
        if [int(r["frame"]) for r in rows] != frames:
            raise ValueError(key)
        vals = np.array([float(r[field]) for r in rows])
        if not np.isfinite(vals).all():
            raise ValueError(field)
        return vals

    path = {"name": "IL_L2_r"}
    old = series(src, "branches", "end_old_mm", path)
    auto = series(src, "branches", "end_auto_mm", path)
    valid = series(src, "branches", "valid", path)
    cap = series(src, "strength", "all_host_extensor_endpoint_Nm")
    need = series(src, "strength", "required_Nm")
    np.testing.assert_allclose(
        need, series(prior, "torque", "gravity_Nm"), rtol=0, atol=1e-6
    )
    if not np.all(cap < need):
        raise ValueError("reassess force diagnosis")
    for mode in ("front", "same", "auto"):
        err = series(
            src, mode + "_capacity", "max_error_Nm", {"group": "all", "cone": "outer"}
        )
        witness = read(src, mode + ("_proof" if mode == "auto" else "_witness"))
        if {int(r["frame"]) for r in witness} != set(frames):
            raise ValueError("proof")
        for r in witness:
            np.testing.assert_allclose(
                float(r["bound"]), err[frames.index(int(r["frame"]))], atol=1e-6, rtol=0
            )
    return old, auto, valid, cap, need


def plot(data):
    old, auto, valid, cap, need = data
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="920" height="418" font-family="DejaVu Sans" fill="#152b42"><rect width="100%" height="100%" fill="#f3f6fa"/>'
    ]

    def label(x, y, s, size=14):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}">{s}</text>')

    label(22, 35, "Squat bottom   /   two separate failure modes", 23)
    label(
        22,
        63,
        "Left: extreme trunk fit, right IL L2 path.     Right: original arm-fit poses, T12-L1 extension.",
        15,
    )
    label(100, 102, "Forced side / shortest path (mm)", 16)
    label(519, 102, "Gravity / extensor endpoint (N m)", 16)
    for i in range(5):
        y = 137 + 47 * i
        label(22, y + 6, "Rep " + str(i + 1))
        for x, v, w, scale in [
            (100, old[i], auto[i], 0.26),
            (520, need[i], cap[i], 3.7),
        ]:
            if x == 100 and valid[i] < 129:
                label(x, y + 6, "Excluded: endpoint inside cylinder")
                continue
            for offset, num, c in [(-12, v, "#b34e2c"), (4, w, "#087a76")]:
                out.append(
                    f'<rect x="{x}" y="{y + offset}" width="{num * scale:.2f}" height="11" rx="3" fill="{c}"/>'
                )
                label(x + 255, y + offset + 10, f"{num:.2f}")
    label(
        22,
        379,
        "The teal bars show two different diagnostics. Changing the route does not close the strength gap.",
    )
    label(
        22,
        401,
        "Five repetitions from one person. Static simulation, no barbell. No strength multiplier applied.",
    )
    return "".join(out) + "</svg>"


if __name__ == "__main__":
    print(plot(verify(*map(Path, sys.argv[1:]))))
