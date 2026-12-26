"""Refine branch transitions on straight lines in coupled trunk coordinates."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from d0_chart import Source
from native_report import save
from trc_cylinder import paths, shortest


def scan(folder, base, other):
    rig = Source(folder)
    m, d = rig.m, rig.d
    mapping = paths(m, folder)
    ids = np.array(list(mapping.values()))
    saved = m.wrap_prm[ids].copy()
    g = m.geom("back_cylinder_l")
    r, half = g.size[:2]
    tx = [m.actuator(n).trnid[0] for n in mapping]
    allids = np.array(
        [
            m.joint(n).qposadr[0]
            for n in rig.axes + ["Abs_r3", "T12_L1_FE", "T12_L1_LB", "T12_L1_AR"]
        ]
    )
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        a, b = [np.load(p / f"dev01_{i}.npz")["qpos"][0] for p in (base, other)]
        d.qpos[:] = a

        def sample(t, a=a, b=b):
            d.qpos[allids] = a[allids] + t * (b[allids] - a[allids])
            m.wrap_prm[ids] = saved
            mj.mj_fwdPosition(m, d)
            old = d.ten_length[tx].copy()
            m.wrap_prm[ids] = -1
            mj.mj_fwdPosition(m, d)
            new = d.ten_length[tx].copy()
            p = (
                d.site_xpos[m.wrap_objid[ids[:, None] + [-1, 1]]] - d.geom_xpos[g.id]
            ) @ d.geom_xmat[g.id].reshape(3, 3)
            gap = np.linalg.norm(p[:, :, :2], axis=2).min(axis=1) - r
            axial = half - abs(p[:, :, 2]).max(axis=1)
            exact = np.array(
                [
                    shortest(pair, r) if dist >= 0 else np.nan
                    for pair, dist in zip(p, gap)
                ]
            )
            chord = np.linalg.norm(p[:, 0] - p[:, 1], axis=1)
            return np.stack([old, new, exact, gap, axial, chord], axis=1)

        grid = np.linspace(0, 1, 129)
        v = np.stack([sample(t) for t in grid])
        for k, name in enumerate(mapping):
            orig, auto, exact, gap, margin, chord = v[:, k].T
            valid = (gap >= 0) & (margin >= 0)
            if not valid.any():
                raise ValueError(name)
            np.testing.assert_allclose(auto[valid], exact[valid], atol=1e-8, rtol=0)
            peak = []
            for j in [0, 1]:
                idx = np.argmax(abs(np.diff(v[:, k, j])))
                lo, hi = grid[idx : idx + 2]
                x, y = v[idx : idx + 2, k, j]
                for _ in range(23):
                    mid = (lo + hi) / 2
                    z = sample(mid)[k, j]
                    if abs(x - z) > abs(z - y):
                        hi, y = mid, z
                    else:
                        lo, x = mid, z
                peak.append(1000 * abs(x - y))
            yield {
                "frame": f,
                "name": name,
                "valid": int(valid.sum()),
                "inside": int((gap < 0).sum()),
                "outside_axial": int((margin < 0).sum()),
                "gap_min_mm": 1000 * min(gap),
                "end_chord_mm": 1000 * chord[-1],
                "end_old_mm": 1000 * orig[-1],
                "end_auto_mm": 1000 * auto[-1],
                "old_jump_mm": peak[0],
                "auto_jump_mm": peak[1],
                "max_valid_error_mm": 1000 * max(abs(auto[valid] - exact[valid])),
            }


if __name__ == "__main__":
    folder, base, other, dest = map(Path, sys.argv[1:])
    save(dest, "branches", list(scan(folder, base, other)))
