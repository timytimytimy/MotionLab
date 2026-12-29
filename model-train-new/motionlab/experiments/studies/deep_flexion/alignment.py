"""Learning-only geometric offsets from an independent IK on each training body."""

import numpy as np
from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import standing
from motionlab.data.reference import Posture, smooth_path
from .profile import assess, hint


def features(m, x, goal, web, output, ticks, options):
    body = Posture(m, x[: m.nq])
    row, end = assess(m, body, hint(web, body), goal + 2.5, **options)
    raw = []
    for p in np.linspace(0.0, 1.0, 26):
        body.set(body.start + 0.5 * (1 - np.cos(np.pi * p)) * (end - body.start))
        raw.append(body.d.qpos.copy())
    path = smooth_path(
        body,
        raw,
        goal + 2.5,
        total=400,
        lim=options["reserve"],
        reserve=options["drift"],
    )
    entries = []
    d = mj.MjData(m)
    for k in ticks:
        positions = []
        for i in (k - 1, k + 1, k):
            t = np.clip(min(i, 400 - i) / 200.0, 0.0, 1.0)
            body.set(path(t))
            positions.append(body.d.qpos.copy())
        d.qpos[:] = positions[-1]
        mj.mj_differentiatePos(m, d.qvel, 0.02, positions[0], positions[1])
        if k in (0, 400):
            d.qvel[:] = 0.0
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        entries.append(output([d])[0])
    return np.array(entries)


def offsets(web, anchor, cfg, task, models, states, options):
    start = stand_state(anchor, standing(anchor, web, cfg["width"], pitch=cfg["pitch"]))
    ticks = np.r_[0, np.cumsum(task.ref["ticks"])]
    before = features(anchor, start, cfg["goal"], web, task.out, ticks, options)
    samples = np.stack(
        [
            features(m, x, cfg["goal"], web, task.out, ticks, options)
            for m, x in zip(models, states, strict=True)
        ]
    )
    return samples - before
