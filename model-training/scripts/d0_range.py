"""Audit all limited joints after completion of W0 dependent variables."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from d0_ground import Retarget
from exact_joints import Exact
from native_report import save


def evaluate(folder, src):
    ex = Exact(folder)
    rig = Retarget()
    m = rig.m
    files = sorted(src.glob("*.npz"))
    if len(files) != 6:
        raise ValueError("development set only")
    for f in files:
        with np.load(f, allow_pickle=False) as raw:
            q, t = raw["qpos"], raw["time"]
        if q.shape != (len(t), m.nq) or not np.isfinite(q).all():
            raise ValueError("invalid pose")
        for j in np.flatnonzero(m.jnt_limited):
            n = m.joint(j).name
            lo, hi = m.jnt_range[j]
            x = q[:, m.jnt_qposadr[j]]
            margin = np.minimum(x - lo, hi - x)
            if min(margin) > 1e-5:
                continue
            velocity = np.diff(x) / np.diff(t)
            row = dict(
                case=f.stem,
                name=n,
                fit=int(n in rig.names),
                dependent=int(j in m.eq_obj1id),
                unit="m" if m.jnt_type[j] == 2 else "rad",
                n=len(t),
                min_margin=margin.min(),
                near=sum(margin < 1e-5),
                violations=sum(margin < -1e-8),
                peak_speed=max(abs(velocity)),
                source_min_margin=None,
                source_violations=None,
                peak_curve_error=None,
            )
            if n.startswith("knee_angle") and n in ex.curves:
                master, func = ex.curves[n]
                u = q[:, m.joint(master).qposadr[0]]
                z = np.array([func.calcValue(os.Vector(1, float(xi))) for xi in u])
                near = np.minimum(z - lo, hi - z)
                row.update(
                    source_min_margin=near.min(),
                    source_violations=sum(near < -1e-8),
                    peak_curve_error=max(abs(z - x)),
                )
            yield row


if __name__ == "__main__":
    folder, src, dst = map(Path, sys.argv[1:4])
    dst.mkdir(exist_ok=True, parents=True)
    save(dst, sys.argv[4], list(evaluate(folder, src)))
