"""Shared anatomical indices, stable condition labels and neutral body measurements."""

import hashlib

import numpy as np

from motionlab.body.physics import independent, mj, project


FEET = ("calcn_r", "toes_r", "calcn_l", "toes_l")


class Anatomy:
    def __init__(self, m):
        if m.nu != 354 or m.opt.timestep != 0.002 or m.na != m.nu:
            raise ValueError("Expected a 354-muscle, 500 Hz model")
        self.m = m
        self.idx = independent(m)
        self.feet = [m.body(n).id for n in FEET]
        self.head = m.body("head").id
        self.knees = [m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"]
        self.hips = [m.body(f"femur_{s}").id for s in "rl"]
        self.shins = [m.body(f"tibia_{s}").id for s in "rl"]


def stand_state(m, web):
    return np.r_[web["stand"], np.zeros(m.nv), web["activation"]]


def measurements(m, initial):
    """Heel separation and neutral segment dimensions, measured in metres."""
    d = mj.MjData(m)
    project(m, d)

    def distance(a, b):
        return np.linalg.norm(d.body(a).xpos - d.body(b).xpos)

    parts = [
        np.mean([distance(a + "_" + s, b + "_" + s) for s in "rl"])
        for a, b in (("femur", "tibia"), ("tibia", "talus"))
    ]
    span = d.body("lumbar1").xpos[2] - d.body("sacrum").xpos[2]
    d.qpos[:] = initial[: m.nq]
    mj.mj_kinematics(m, d)
    width = d.body("calcn_l").xpos[1] - d.body("calcn_r").xpos[1]
    return np.array([width, *parts, span])


def key(width, shape):
    return "-".join(f"{v:g}" for v in (width, *shape.values()))


PROVENANCE_FIELDS = (
    "body_pos",
    "body_mass",
    "body_ipos",
    "body_inertia",
    "body_iquat",
    "site_pos",
    "geom_pos",
    "geom_size",
    "geom_friction",
    "eq_data",
    "jnt_range",
    "actuator_gainprm",
    "actuator_biasprm",
    "actuator_lengthrange",
    "actuator_dynprm",
    "actuator_ctrlrange",
    "wrap_prm",
)


def provenance(m):
    digest = hashlib.sha256()
    for name in PROVENANCE_FIELDS:
        digest.update(getattr(m, name).tobytes())
    return digest.hexdigest()
