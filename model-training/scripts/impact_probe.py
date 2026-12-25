"""Separate depth at first detection and subsequent compression in native contact."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from plate_reference import fixture


def impact(mm, ms):
    m, d = fixture(mm, ms, True)
    h = m.opt.timestep
    rows = []
    impulse = 0.0
    for i in range(round(500 / ms)):
        v = d.qvel[2]
        mj.mj_step(m, d)
        dz = abs(d.geom_xmat[1, 8])
        gap = 1000 * (d.geom_xpos[1, 2] - 0.125 * dz - 0.1 * np.sqrt(1 - dz**2))
        force = 0.0
        for k in range(d.ncon):
            f = np.zeros(6)
            mj.mj_contactForce(m, d, k, f)
            c = d.contact[k]
            if c.geom[0] != 0:
                raise ValueError(c.geom)
            force += (c.frame.reshape(3, 3).T @ f[:3])[2]
        impulse += force * h
        rows.append(
            (i * ms, gap, v, force, impulse - 10 * (d.qvel[2] + 9.81 * (i + 1) * h))
        )
    a = np.array(rows)
    onset = np.flatnonzero(a[:, 3] > 0)[0]
    peak = a[:, 1].argmin()
    return dict(
        height_mm=mm,
        ms=ms,
        touch_ms=a[onset, 0],
        v_m_s=a[onset, 2],
        first_mm=-a[onset, 1],
        continued_mm=a[onset, 1] - a[peak, 1],
        peak_mm=-a[peak, 1],
        compression_ms=a[peak, 0] - a[onset, 0],
        peak_N=a[:, 3].max(),
        settled_mm=-a[-1, 1],
        momentum_error_Ns=max(abs(a[:, 4])),
    ), a


if __name__ == "__main__":
    save(
        Path(sys.argv[1]),
        "impact",
        [
            impact(x, s)[0]
            for x in [0, 10, 25, 50, 100, 150, 200]
            for s in [1, 0.5, 0.25]
        ],
    )
