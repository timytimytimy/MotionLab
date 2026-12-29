"""Native MuJoCo. Read physical measurements without scoring the task."""

import numpy as np
import torch

from motionlab.body.anatomy import Anatomy
from motionlab.infra.native_batch import NativeBatch
from motionlab.body.physics import mj


class NativeWorld(Anatomy):
    device = torch.device("cpu")
    dtype = torch.float64
    engine = "native"

    def __init__(self, m, lanes, threads, *, subjects=None, trace_limits=False):
        super().__init__(m)
        self.lanes = lanes
        models, ids = subjects if subjects is not None else ([m], [0] * lanes)
        if (
            models[0] is not m
            or len(ids) != lanes
            or set(ids) != set(range(len(models)))
        ):
            raise ValueError("Mismatched models and lanes")
        for other in models[1:]:
            a = Anatomy(other)
            if (m.nq, m.nv) != (other.nq, other.nv) or any(
                not np.array_equal(getattr(a, k), getattr(self, k))
                for k in ("head", "knees", "feet", "hips", "shins", "idx")
            ):
                raise ValueError("Different observation layout")
        self.models = [models[i] for i in ids]
        self.ds = [mj.MjData(model) for model in self.models]
        self.pool = NativeBatch(
            m,
            self.ds,
            threads,
            clearance_ids=self.idx,
            models=self.models,
            trace_limits=trace_limits,
        )
        self.joint_trace = (
            torch.from_numpy(self.pool.joint_trace) if trace_limits else None
        )
        self.x = np.empty((lanes, m.nq + m.nv + m.na))
        self.state = torch.from_numpy(self.x)
        self.points = np.array([*self.feet, *self.hips, *self.shins, self.head])

    def start(self, initial):
        if tuple(initial.shape) != self.x.shape:
            raise ValueError("One initial physical state per world")
        self.x[:] = np.asarray(initial)
        for m, d, row in zip(self.models, self.ds, self.x, strict=True):
            mj.mj_resetData(m, d)
            mj.mj_setState(m, d, np.r_[0.0, row], mj.mjtState.mjSTATE_FULLPHYSICS)
            mj.mj_forward(m, d)
        self.c0 = np.array([d.subtree_com[1] for d in self.ds])
        self.f0 = np.array([d.xpos[self.feet, :2] for d in self.ds])
        return self.state

    def reset_lanes(self, rows, initial):
        """Reset only finished worlds, leaving all other solver state untouched."""
        if np.shape(initial) != (len(rows), self.x.shape[1]):
            raise ValueError("Expected one reset state per selected world")
        self.x[rows] = initial
        for i in rows:
            d, m = self.ds[i], self.models[i]
            mj.mj_resetData(m, d)
            mj.mj_setState(m, d, np.r_[0.0, self.x[i]], mj.mjtState.mjSTATE_FULLPHYSICS)
            mj.mj_forward(m, d)
            self.c0[i] = d.subtree_com[1]
            self.f0[i] = d.xpos[self.feet, :2]

    def step(self, u, *, active=None):
        loads = self.pool.integrate(u.numpy(), active=active)
        m = self.m
        q = np.stack([d.qpos for d in self.ds])
        self.x[:, : m.nq] = q
        self.x[:, m.nq : m.nq + m.nv] = [d.qvel for d in self.ds]
        self.x[:, m.nq + m.nv :] = [d.act for d in self.ds]
        p = np.stack([d.xpos[self.points] for d in self.ds])
        c = (self.c0 - [d.subtree_com[1] for d in self.ds]) * 1000.0
        self.foot_delta = p[:, :4, :2] - self.f0
        self.loads = loads
        foot = np.linalg.norm(self.foot_delta, axis=2).max(1) * 1000.0
        gap = (p[:, 4:6, 2] - p[:, 6:8, 2]) * 1000.0
        score = np.column_stack(
            (
                c,
                foot,
                np.rad2deg(q[:, self.knees]),
                gap,
                np.rad2deg(self.pool.margin),
                p[:, 8, 2],
                loads[:, :, :2].min(axis=(1, 2)),
                loads[:, :, 2].max(1),
            )
        )
        return self.state, torch.from_numpy(score)

    def close(self):
        self.pool.close()


def backend(m, lanes, threads, device, *, subjects=None):
    if device == "native":
        return NativeWorld(m, lanes, threads, subjects=subjects)
    from motionlab.infra.warp import WarpWorld

    return WarpWorld(m, lanes, device, subjects=subjects)
