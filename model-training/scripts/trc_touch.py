"""Kinematic first contact on one finite shaft. No muscle or grip-force claims."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from scipy.optimize import brentq
from trc_digits import groups
from trc_grasp import Rig, Shaft, radial, scan


def finger(name):
    if "thumb" in name or name.startswith("firstmc"):
        return 1
    for k, root in enumerate(["secondmc", "thirdmc", "fourthmc", "fifthmc"], 2):
        if name.startswith((root, str(k))):
            return k
    raise ValueError(name)


def close(r, f, deg, level, center, R, sides):
    m, d = r.m, r.d
    start = d.qpos.copy()
    records = []
    for j, (rows, idx, bounds) in enumerate(groups(r)):
        s = "lr"[j // 5]
        digit = 1 + j % 5
        pads = [g for g in sides[s] if finger(m.body(m.geom_bodyid[g]).name) == digit]
        names = [r.names[k - 6] for k in rows]
        change = np.array(["flexion" in n for n in names])
        upper = np.where(change, bounds[:, 1], start[idx])

        def distance(x, ids=idx, goal=upper, p=pads):
            d.qpos[ids] = start[ids] + x * (goal - start[ids])
            mj.mj_fwdPosition(m, d)
            return min(radial(m, d, g, center, R) for g in p)

        initial = distance(0.0)
        if initial <= 0:
            raise ValueError("overlap")
        hit = None
        for t in range(1, 33):
            if distance(t / 32) <= 0:
                hit = brentq(distance, (t - 1) / 32, t / 32, xtol=1e-11)
                if abs(distance(hit)) > 1e-6:
                    raise ValueError("gap")
                break
        mode = "flexion"
        if hit is None and digit == 1:
            # Test each thumb axis toward each documented endpoint separately.
            choices = []
            for i, n in enumerate(names):
                for k in (0, 1):
                    z = start[idx].copy()
                    z[i] = bounds[i, k]
                    for t in range(1, 33):
                        if distance(t / 32, goal=z) <= 0:
                            frac = brentq(
                                lambda a, z=z: distance(a, goal=z),
                                (t - 1) / 32,
                                t / 32,
                                xtol=1e-11,
                            )
                            choices.append(
                                (frac * abs(z[i] - start[idx[i]]), n, k, z, frac)
                            )
                            break
            if choices:
                _, n, k, z, hit = min(choices, key=lambda a: a[0])
                mode = n + ("_min" if k == 0 else "_max")
                distance(hit, goal=z)
        if hit is None:
            distance(0.0)
        records.append((s, digit, pads, initial, hit, mode))
    for s, digit, pads, old, hit, mode in records:
        thumb = [a for a in sides[s] if "thumb" in m.body(m.geom_bodyid[a]).name]
        fingers = [a for a in sides[s] if "ph" in m.body(m.geom_bodyid[a]).name]
        clearance = min(
            mj.mj_geomDistance(m, d, a, b, 0.2, None) for a in thumb for b in fingers
        )
        now = min(radial(m, d, g, center, R) for g in pads)
        if now < -1e-6 or (hit is not None and abs(now) > 1e-6):
            raise ValueError("joint clearance")
        yield {
            "frame": f,
            "chart": deg,
            "level": level,
            "side": s,
            "digit": digit,
            "start_mm": old,
            "path_fraction": hit,
            "path": mode,
            "thumb_to_fingers_mm": clearance * 1000,
            "reached": hit is not None,
            "end_mm": now,
        }
    d.qpos[:] = start
    mj.mj_forward(m, d)


if __name__ == "__main__":
    folder, lib, source, path, poses, dest = map(Path, sys.argv[1:])
    with poses.open() as fp:
        records = list(csv.DictReader(fp))
    results = []

    def collect(*args):
        results.extend(close(*args))

    rows = list(
        scan(
            Rig(folder, lib, source, thumb=True, equipment=Shaft(20)),
            path,
            records,
            collect,
        )
    )
    save(dest, "grasp", rows)
    save(dest, "touch", results)
