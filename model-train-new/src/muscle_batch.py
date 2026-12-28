"""Single-movement rollouts on native MuJoCo and MuJoCo Warp.

One model per batch, individual initial states for all lanes. The native
implementation also measures clearance at every 2 ms integration step.
Only start() can write initial positions, speeds and activations. A policy
only receives body state and only delivers muscle excitations.
"""

import numpy as np
import torch

from data import FEET
from native_batch import NativeBatch
from physics import independent, mj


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


class NativeWorld(Anatomy):
    device = torch.device("cpu")
    dtype = torch.float64
    engine = "native"

    def __init__(self, m, lanes, threads):
        super().__init__(m)
        self.lanes = lanes
        self.ds = [mj.MjData(m) for _ in range(lanes)]
        self.pool = NativeBatch(m, self.ds, threads, clearance_ids=self.idx)
        self.x = np.empty((lanes, m.nq + m.nv + m.na))
        self.state = torch.from_numpy(self.x)
        self.points = np.array([*self.feet, *self.hips, *self.shins, self.head])

    def start(self, initial):
        if tuple(initial.shape) != self.x.shape:
            raise ValueError("One initial physical state per world")
        self.x[:] = np.asarray(initial)
        for d, row in zip(self.ds, self.x, strict=True):
            mj.mj_resetData(self.m, d)
            mj.mj_setState(self.m, d, np.r_[0.0, row], mj.mjtState.mjSTATE_FULLPHYSICS)
            mj.mj_forward(self.m, d)
        self.c0 = np.array([d.subtree_com[1] for d in self.ds])
        self.f0 = np.array([d.xpos[self.feet, :2] for d in self.ds])
        return self.state

    def step(self, u):
        loads = self.pool.integrate(u.numpy())
        m = self.m
        q = np.stack([d.qpos for d in self.ds])
        self.x[:, : m.nq] = q
        self.x[:, m.nq : m.nq + m.nv] = [d.qvel for d in self.ds]
        self.x[:, m.nq + m.nv :] = [d.act for d in self.ds]
        p = np.stack([d.xpos[self.points] for d in self.ds])
        c = (self.c0 - [d.subtree_com[1] for d in self.ds]) * 1000.0
        foot = np.linalg.norm(p[:, :4, :2] - self.f0, axis=2).max(1) * 1000.0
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


def backend(m, lanes, threads, device):
    if device == "native":
        return NativeWorld(m, lanes, threads)
    from warp_batch import WarpWorld

    return WarpWorld(m, lanes, device)


def credit(measures, goal):
    """Terminal return of the original PPO experiment, respecting failure masks.

    Column order: COM delta XYZ (mm), foot drift (mm), both knee angles
    (degrees), both hip-minus-knee heights (mm), minimum clearance (degrees),
    head height (m), minimum bilateral and maximum other support (N).
    After a violation only the preceding physical prefix and its length count.
    """
    period, lanes, d = measures.shape
    if period <= 50 or d != 12:
        raise ValueError("Incomplete episode measurements")
    z = measures[:, :, 2]
    knees = measures[:, :, 4:6]
    valid = (measures[:, :, :2].abs().amax(2) < 30) & (measures[:, :, 3] < 30)
    valid &= (measures[:, :, 8] >= 0) & (measures[:, :, 9] >= 0.7)
    valid &= (measures[:, :, 10] > 0) & (measures[:, :, 11] < 1)
    live = valid.to(torch.int32).cummin(0).values.bool()
    length = live.sum(0)
    depth, peak = z.masked_fill(~live, -torch.inf).max(0)
    depth = torch.where(length > 0, depth, 0.0)
    tail = z[-50:].abs().amax(0)
    speed = torch.diff(z[-51:], dim=0).abs().amax(0) * 100.0
    error = (knees[-50:] - knees[0]).abs().amax((0, 2))
    low = measures[peak, torch.arange(lanes, device=z.device)]
    bottom = low[:, 6:8].amax(1)
    return_ok = (tail <= 10) & (speed < 60) & (error < 5)
    stood = (length == period) & (peak > 0) & (peak < period - 50) & return_ok
    stood &= ((low[:, 4:6] - knees[0]) > 15).all(1)
    hit = stood & (depth >= goal) & (depth <= goal + 5.0) & (bottom < 0)
    margin = measures[:, :, 8].amin(0)
    value = -torch.sqrt(1 + ((depth - goal - 2.5) / 2).square())
    value = value - (tail / 12 + speed / 100 + error / 7).clamp_max(25) + 3 * stood
    value = value - ((0.12 - margin) * 6).clamp(0, 15) + 1.5 * (hit & (margin > 0))
    # Failed trajectories have the same prefix-only return as repeated_credit.
    partial = torch.minimum(
        -torch.sqrt(1 + ((depth - goal - 2.5) / 2).square()),
        -30.0 - 20.0 * (1.0 - length / period),
    )
    score = torch.where(length == period, value, partial)
    return {
        "score": score,
        "valid": length,
        "hit": hit,
        "depth": depth,
        "margin": margin,
        "bilateral": bottom < 0,
        "returned": return_ok & (length == period),
    }
