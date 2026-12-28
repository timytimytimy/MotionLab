"""Single-movement rollouts on native MuJoCo and MuJoCo Warp.

One topology per batch, individual bodies and initial states per lane. The native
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

    def step(self, u, *, active=None):
        loads = self.pool.integrate(u.numpy(), active=active)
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


def control_intact(measures):
    """Unchanged task and support gates, independent of the joint residual."""
    ok = (measures[..., :2].abs().amax(-1) < 30) & (measures[..., 3] < 30)
    ok &= (measures[..., 9] >= 0.7) & (measures[..., 10] > 0)
    return ok & (measures[..., 11] < 1)


def strict_terminal(measures):
    """The environment's irreversible terminal mask for the strict experiment.

    Recoverable limit experiments may only use the full physical history.
    """
    return ~(control_intact(measures) & (measures[..., 8] >= 0))


def limit_scales(m):
    """Conservative diagnostic scales, not an anatomical or numerical allowance."""
    ids = independent(m)
    dt = m.opt.timestep
    tau, width = m.jnt_solref[ids, 0], m.jnt_solimp[ids, 2]
    if (
        not np.all(m.jnt_type[ids] == mj.mjtJoint.mjJNT_HINGE)
        or not np.all(m.jnt_limited[ids])
        or np.any(m.jnt_margin[ids] != 0)
        or min(tau) < dt
        or min(width) <= 0
    ):
        raise ValueError("Expected limited hinges with positive solver time constants")
    return float(np.rad2deg(min(width))), int(np.floor(min(tau) / dt))


def substep_clearance(world):
    trace = world.joint_trace
    if trace is None:
        raise ValueError("Enable per-substep monitoring")
    if world.engine == "native":
        lo, hi = torch.from_numpy(world.m.jnt_range[world.idx].T)
    else:
        lo, hi = world.lo, world.hi
    return torch.rad2deg(torch.minimum(trace - lo, hi - trace).amin(-1))


def recovered_ticks(clearance, intact, width_deg, max_steps):
    """Only retain short, fully re-entered excursions for *learning*.

    clearance is (ticks, lanes, five substeps) in degrees. Every contiguous
    excursion must return inside before another task failure. A sustained or
    large violation vetoes the entire event, including a small first sample.
    A new event in the same tick must independently qualify.
    """
    if (
        clearance.shape != (*intact.shape, 5)
        or intact.ndim != 2
        or intact.dtype != torch.bool
        or width_deg <= 0
        or max_steps < 1
    ):
        raise ValueError("Invalid joint event history")
    n, lanes = intact.shape
    residual = clearance.transpose(1, 2).reshape(n * 5, lanes)
    live = intact.repeat_interleave(5, dim=0)
    index = torch.arange(n * 5, device=residual.device)[:, None]
    over = residual < 0
    begin = torch.where(~over, index + 1, 0).cummax(0).values

    def upcoming(mask):
        t = torch.where(mask, index, n * 5)
        return t.flip(0).cummin(0).values.flip(0)

    end = upcoming(~over)
    bad = (residual < -width_deg) | ~live | ~torch.isfinite(residual)
    previous = torch.where(bad, index, -1).cummax(0).values
    micro = (
        over & (previous < begin) & (end < upcoming(bad)) & (end - begin <= max_steps)
    )
    admissible = (~over | micro).reshape(n, 5, lanes).all(1)
    return admissible & (clearance.amin(2) < 0)


def credit(measures, goal, *, recovered=None):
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
    if recovered is not None:
        if recovered.shape != z.shape or recovered.dtype != torch.bool:
            raise ValueError("Invalid recovery mask")
        valid = control_intact(measures) & ((measures[:, :, 8] >= 0) | recovered)
    else:
        valid = ~strict_terminal(measures)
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
    margin = measures[:, :, 8].amin(0)
    # Never turn a recovered episode into a certified success.
    hit = stood & (depth >= goal) & (depth <= goal + 5.0) & (bottom < 0) & (margin >= 0)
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
