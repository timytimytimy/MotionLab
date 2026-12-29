"""Geometry-only folding measurements; never a dynamics pass."""

import numpy as np
from motionlab.body.physics import independent
from motionlab.body.subjects import Shape, build
from motionlab.data.reference import Posture
from motionlab.data.artifacts import write_csv


def closure(d, side):
    hip, knee, ankle = [
        d.body(name + "_" + side).xpos for name in ("femur", "tibia", "talus")
    ]
    a, b = hip - knee, ankle - knee
    angle = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
    return np.degrees(angle), np.linalg.norm(hip - ankle) * 1000


def scan(m):
    p = Posture(m, m.qpos0)
    joints = [m.joint("knee_angle_" + s).id for s in "rl"]
    ids = independent(m)
    i = [6 + list(ids).index(j) for j in joints]
    y = p.start.copy()
    rows = []
    for angle in np.linspace(*m.jnt_range[joints[0]], 601):
        y[i] = angle
        p.set(y)
        rows.append([closure(p.d, s) for s in "rl"])
    rows = np.array(rows)
    return dict(
        knee_max_deg=np.degrees(m.jnt_range[joints[0], 1]),
        min_inside_deg=rows[:, :, 0].min(),
        min_hip_ankle_mm=rows[:, :, 1].min(),
        n=len(rows),
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    data = []
    for delta in [
        np.zeros(3),
        *np.diag([0.04, 0.02, 0.10]),
        *-np.diag([0.04, 0.02, 0.10]),
    ]:
        s = Shape(*(1 + delta))
        row = dict(femur=s.femur, tibia=s.tibia, lumbar=s.lumbar, **scan(build(s)))
        print(row, flush=True)
        data.append(row)
    write_csv(Path(sys.argv[1]), data)
