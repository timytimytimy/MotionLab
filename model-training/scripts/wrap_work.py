"""Directional derivative closure on whole-body interpolations, including silent switches."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from il_boundary import allow_both_sides
from joint_audit import limits, random_pose
from joint_source import model
from mechanics import independent, project
from native_report import save


def worst(folder, N=24, free=False):
    m = model(folder)
    if free:
        allow_both_sides(m, folder)
    d = mj.MjData(m)
    rng = np.random.default_rng(2601)
    dom, _ = limits(m, folder)
    col = m.jnt_qposadr[independent(m)]
    J = np.zeros((m.nu, m.nv))
    tids = m.actuator_trnid[:, 0]

    def pose():
        random_pose(m, d, dom, rng)
        return d.qpos[col].copy()

    def sample(q, v):
        d.qpos[col] = q
        B = project(m, d)
        mj.mju_sparse2dense(
            J, d.actuator_moment, d.moment_rownnz, d.moment_rowadr, d.moment_colind
        )
        return d.actuator_length.copy(), J @ (B @ v), d.ten_wrapnum[tids]

    def err(a, b, h):
        return b[0] - a[0] - h * 0.5 * (a[1] + b[1])

    peaks = np.full(m.nu, -1.0)
    keep = {}
    for k in range(N):
        x = pose()
        v = pose() - x
        prev = sample(x, v)
        for j in range(64):
            y = sample(x + v * ((j + 1) / 64), v)
            residual = abs(err(prev, y, 1 / 64))
            for i in np.flatnonzero(residual > peaks):
                keep[i] = (k, x, v, j, prev, y)
            peaks = np.maximum(peaks, residual)
            prev = y
    for i in range(m.nu):
        k, x, v, j, a, b = keep[i]
        lft = j / 64
        step = 1 / 64
        row = dict(name=m.actuator(i).name, line=k, cell=j, coarse_mm=1000 * peaks[i])
        if peaks[i] > 1e-6:
            for depth in range(1, 22):
                step /= 2
                mid = sample(x + v * (lft + step), v)
                if abs(err(a, mid, step)[i]) >= abs(err(mid, b, step)[i]):
                    b = mid
                else:
                    lft += step
                    a = mid
                if depth in (7, 14, 21):
                    row["mm" + str(depth)] = 1000 * err(a, b, step)[i]
            row.update(
                fraction=lft + step / 2,
                before=a[2][i],
                after=b[2][i],
                delta_mm=1000 * (b[0][i] - a[0][i]),
            )
        else:
            row.update(
                mm7=None,
                mm14=None,
                mm21=None,
                fraction=None,
                before=None,
                after=None,
                delta_mm=None,
            )
        yield row


if __name__ == "__main__":
    free = "--all" in sys.argv
    save(
        Path(sys.argv[2]),
        "candidate" if free else "original",
        list(worst(Path(sys.argv[1]), free=free)),
    )
