"""Diagnostic bridge only. No reference motion, policy update or simulator write."""

import numpy as np
import mujoco as mj
import torch
from body_variant import SC, AC
from body_rollout import arms
from command_actor import Actor
from command_probe import Feedback
from w0_imagine import (
    BODIES, TERMS, Native, SkeletonKinematics, MuscleGeometry, StepCtx,
    TrackingHeads, fixture,
)
from muscle_supermimic.tasks.tracking.mdp.heads import rel_sites
from muscle_supermimic.utils.rotations import quat_to_mat


def tensor(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32)[None]


def body_sites(m, d):
    ids = [m.body(n).id for n in BODIES]
    vel = []
    for i in ids:
        J = np.empty((6, m.nv))
        mj.mj_jacBody(m, d, J[:3], J[3:], i)
        vel.append(J @ d.qvel)
    vel = np.array(vel)
    return rel_sites(
        tensor(d.xpos[ids]), tensor(d.xmat[ids].reshape(-1, 3, 3)),
        tensor(vel[:, :3]), tensor(vel[:, 3:]),
    )


def joint_ids(m, names):
    ids = [m.joint(n).id for n in names]
    if len(set(ids)) != len(names) or not np.isin(m.jnt_type[ids], [2, 3]).all():
        raise ValueError("joint layout")
    return m.jnt_qposadr[ids], m.jnt_dofadr[ids]


def vectors(previous, touch):
    u = np.asarray(previous, float)
    f = np.asarray(touch, float)
    if (u.shape != (438,) or f.shape != (4,) or not np.isfinite(np.r_[u, f]).all()
            or min(f) < 0 or min(u) < 0 or max(u) > 1):
        raise ValueError("invalid action or touch")
    return u, f


class PreciseMuscles:
    """Preserve pretrained observation layout; resolve wrap branches before rounding."""

    def __init__(self, model):
        self.geo = MuscleGeometry(model, "cpu", dtype=torch.float64)

    def length_velocity(self, q, v):
        return self.geo.length_velocity(q.double(), v.double())

    def force(self, length, speed, act):
        return self.geo.force(length, speed, act.double())


class Bridge:
    def __init__(self, s, b, pi):
        self.b = b
        self.names = list(s.names)
        old = fixture(False).compile()
        kin = SkeletonKinematics(BODIES, "cpu", old)
        self.feedback = Feedback(kin, MuscleGeometry(old, "cpu"))
        self.m = m = s.live.boundary[1].model
        legacy = [old.actuator(i).name for i in range(old.nu)]
        hand = [n for n in self.names[:416] if n not in legacy]
        self.actor = Actor(pi, legacy, self.names, hand, self.names[416:]).eval()
        self.cols = [[self.names.index(n) for n in group] for group in self.actor.parts]
        if (len(self.names) != 438 or list(b.case.names) != self.names[:416]
                or [m.actuator(i).name for i in b.ids] != self.names[:416]):
            raise ValueError("force layout")
        self.ind = joint_ids(m, [old.joint(i).name for i in kin.info.indep_ids])
        shared = [old.joint(i).name for i in range(1, old.njnt)]
        self.all = joint_ids(m, shared)
        fingers = [
            m.joint(i).name for i in range(1, m.njnt)
            if m.joint(i).name not in shared
            and not m.joint(i).name.startswith(("T12_", "wrist_hand_"))
        ]
        if len(fingers) != 40:
            raise ValueError("fingers")
        self.local = [
            joint_ids(m, fingers),
            joint_ids(m, [j + "_" + side for side in "rl" for j in SC + AC]),
        ]
        self.feet = [m.body(n).id for n in ("calcn_r", "toes_r", "calcn_l", "toes_l")]
        self.floor = m.geom("floor").id

    def read(self, s, obs, prev, *, saved_touch=None):
        k, src, fiber = s.live.boundary
        if (list(s.names) != self.names or src.model is not self.m
                or set(obs) != {"qpos", "qvel", "activation"}):
            raise ValueError("session")
        if saved_touch is None and k and not hasattr(s.live, "u"):
            raise ValueError("first observation after restore needs previous contact")
        prev, touch = vectors(
            prev, Native.forces(self, src) if saved_touch is None else saved_touch
        )
        m = self.m
        d = mj.MjData(m)
        d.qpos[:] = obs["qpos"]
        d.qvel[:] = obs["qvel"]
        for a, b in [
            (d.qpos, src.qpos), (d.qvel, src.qvel),
            (obs["activation"], s.live.drive.history[-1]),
        ]:
            np.testing.assert_array_equal(a, b)
        mj.mj_step1(m, d)
        self.b.routes.apply(m, d)
        L = d.actuator_length[self.b.ids]
        V = -arms(m, d, np.eye(m.nv))[self.b.ids] @ d.qvel
        act = obs["activation"]
        # Mirror the next force evaluation at current activation on a private copy.
        if s.method != "euler":
            raise ValueError("Euler diagnostic only")
        _, F, _ = self.b.case.step(L, fiber.copy(), act[:416], m.opt.timestep)
        ix = self.cols[0]
        q, v = self.ind
        R = quat_to_mat(tensor(d.qpos[3:7]))
        state = (
            tensor(d.qpos[:3]), R @ self.feedback.kin.R_off,
            tensor(d.qvel[:3]), (R @ tensor(d.qvel[3:6])[..., None]).squeeze(-1),
            tensor(d.qpos[q]), tensor(d.qvel[v]), tensor(act[ix]), tensor(touch),
        )
        ctx = StepCtx(state, None, tensor(prev[ix]))
        projected = [getattr(TrackingHeads, n)(self.feedback, ctx) for n in TERMS]
        if isinstance(self.feedback.geo, PreciseMuscles):
            projected[4:7] = [x.float() for x in projected[4:7]]
        measured = projected.copy()
        q, v = self.all
        measured[1] = tensor(d.qpos[q])
        measured[3] = tensor(d.qvel[v])
        # Upstream actuator force is signed, positive fiber tension pulls.
        measured[4:7] = [tensor(a[ix]) for a in (L, V, -F)]
        measured[10:] = [x.flatten(1) for x in body_sites(m, d)]
        local = [
            tensor(np.r_[d.qpos[q], d.qvel[v], act[col], prev[col]])
            for (q, v), col in zip(self.local, self.cols[1:], strict=True)
        ]
        return projected, measured, local
