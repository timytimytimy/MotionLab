"""Horizontal calcaneus-to-toe direction. Positive angles point outwards."""

import numpy as np
from .physics import mj


def toe_axis(m, x):
    d = mj.MjData(m)
    d.qpos[:] = x[: m.nq]
    mj.mj_kinematics(m, d)
    pair = []
    for side, sign in (("r", -1), ("l", 1)):
        v = d.body("toes_" + side).xpos - d.body("calcn_" + side).xpos
        pair.append(np.rad2deg(np.arctan2(sign * v[1], v[0])))
    return pair
