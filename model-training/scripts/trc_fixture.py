"""Private matched starts for CPU 135. Never include these arrays in published evidence."""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from trc_combined import FRAMES, Posed, Rig, capture, hand
from trc_interior import Interior


def build(folder, lib, source, mass):
    r = Rig(folder, lib, source, thumb=True, equipment=Posed(mass))
    return r


def surface(r):
    for g in range(r.m.ngeom):
        if hand(r.m, g):
            r.m.geom_margin[g] = 0
            r.m.geom_gap[g] = 0


def key(r, root, poses):
    h = hashlib.sha256()
    for path in [
        poses,
        *[p / f"dev01_{i}.npz" for i in range(1, 6) for p in (root, r.source)],
    ]:
        h.update(path.read_bytes())
    for name in (
        "trc_interior",
        "trc_grasp",
        "trc_touch",
        "trc_combined",
        "trc_rig",
        "trc_fixture",
    ):
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    for a in (r.m.jnt_range, r.m.jnt_axis, r.m.geom_size, r.m.body_pos, r.m.body_quat):
        h.update(a.tobytes())
    return h.hexdigest()


def starts(r, root, poses, cache):
    identity = key(r, root, poses)
    if not cache.exists():
        with poses.open() as fp:
            records = list(csv.DictReader(fp))
        matched = [
            (row, q)
            for row, q in capture(r, root, records, Interior(r))
            if row["level"] == 4 and row["chart"] in (30, 60)
        ]
        if len(matched) != 10 or any(
            row["axes"] or row["min_gap_mm"] < -1e-6 for row, q in matched
        ):
            raise ValueError("coverage")
        with cache.open("xb") as fp:
            np.savez_compressed(
                fp,
                identity=identity,
                allow_training=False,
                qpos=np.array([q for row, q in matched]),
                cases=np.array([[row["frame"], row["chart"]] for row, q in matched]),
            )
    with np.load(cache, allow_pickle=False) as z:
        cases = z["cases"].tolist()
        qpos = z["qpos"]
        if (
            z["identity"].item() != identity
            or z["allow_training"].item() is not False
            or cases != [[f, a] for f in FRAMES for a in (30, 60)]
            or qpos.shape != (10, r.m.nq)
            or not np.isfinite(qpos).all()
        ):
            raise ValueError("cache mismatch")
        return [
            ({"frame": f, "chart": a, "level": 4, "axes": "", "min_gap_mm": 0.0}, q)
            for (f, a), q in zip(cases, qpos, strict=True)
        ]


if __name__ == "__main__":
    folder, lib, source, root, poses, cache = map(Path, sys.argv[1:])
    print(len(starts(build(folder, lib, source, 20), root, poses, cache)))
