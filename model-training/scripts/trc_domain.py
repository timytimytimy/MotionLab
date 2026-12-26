"""Restrict optical IK to the preimage of a limited, coupled abdomen hinge."""

import mujoco as mj
import numpy as np


def preimage(master, child, gain, bias):
    a, b = master
    c, d = child
    if not np.isfinite([a, b, c, d, gain, bias]).all() or a >= b or c >= d or gain == 0:
        raise ValueError("invalid domain")
    x, y = sorted(((c - bias) / gain, (d - bias) / gain))
    out = np.array([max(a, x), min(b, y)])
    if out[0] >= out[1]:
        raise ValueError("empty interior")
    return out


def constrain(rig):
    m = rig.m
    j = m.joint("Abs_r3")
    (i,) = np.flatnonzero(m.eq_obj1id == j.id)
    parent = m.joint(m.eq_obj2id[i])
    name = parent.name
    if not (
        j.limited[0]
        and m.eq_active0[i]
        and name == "flex_extension"
        and m.eq_type[i] == mj.mjtEq.mjEQ_JOINT
        and not m.eq_data[i, 2:5].any()
    ):
        raise ValueError("unexpected abdomen coupling")
    bias, gain = m.eq_data[i, :2]
    bias += m.qpos0[j.qposadr[0]] - gain * m.qpos0[parent.qposadr[0]]
    k = 6 + rig.names.index(name)
    rig.bounds[:, k] = preimage(
        rig.bounds[:, k], j.range, gain * rig.factors[name], bias
    )
