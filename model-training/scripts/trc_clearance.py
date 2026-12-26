"""Audit six cylinder routes before contact initialization, keeping invalid samples explicit."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from native_report import save
from trc_cylinder import install, paths, shortest


def run(folder, roots):
    rig = Source(folder)
    m, d = rig.m, rig.d
    idx = paths(m, folder)
    ids = np.array(list(idx.values()))
    saved = m.wrap_prm[ids].copy()
    install(m, folder)
    auto = m.wrap_prm[ids].copy()
    g = m.geom("back_cylinder_l")
    r, h = g.size[:2]
    tids = [m.actuator(n).trnid[0] for n in idx]
    for label, root in roots.items():
        for i in range(1, 6):
            with np.load(root / f"dev01_{i}.npz") as raw:
                if raw["allow_training"]:
                    raise ValueError("scope")
                q = raw["qpos"]
                frames = raw["frames"]
            values = []
            for f, state in zip(frames, q, strict=True):
                d.qpos[:] = state
                m.wrap_prm[ids] = saved
                mj.mj_fwdPosition(m, d)
                old = d.ten_length[tids].copy()
                m.wrap_prm[ids] = auto
                mj.mj_fwdPosition(m, d)
                new = d.ten_length[tids].copy()
                p = (
                    d.site_xpos[m.wrap_objid[ids[:, None] + [-1, 1]]]
                    - d.geom_xpos[g.id]
                ) @ d.geom_xmat[g.id].reshape(3, 3)
                for n, pair, l1, l2 in zip(idx, p, old, new, strict=True):
                    gap = min(np.linalg.norm(pair[:, :2], axis=1)) - r
                    axial = h - max(abs(pair[:, 2]))
                    valid = gap >= 0 and axial >= 0
                    err = abs(shortest(pair, r) - l2) if valid else 0
                    if err > 1e-8:
                        raise ValueError((n, f, err))
                    values.append([gap, axial, valid, err, abs(l2 - l1)])
            gap, axial, valid, err, change = np.array(values).T
            yield {
                "mode": label,
                "rep": i,
                "frames": len(q),
                "paths": len(values),
                "inside": int(sum(gap < 0)),
                "axial_out": int(sum(axial < 0)),
                "validated": int(sum(valid)),
                "min_gap_mm": min(gap) * 1000,
                "max_change_mm": max(change) * 1000,
                "max_valid_error_mm": max(err) * 1000 if valid.any() else None,
            }


if __name__ == "__main__":
    folder, dest, *roots = map(Path, sys.argv[1:])
    save(
        dest,
        "clearance",
        list(
            run(
                folder,
                dict(
                    zip(
                        ["feet", "upper", "constrained", "same", "front"],
                        roots,
                        strict=True,
                    )
                ),
            )
        ),
    )
