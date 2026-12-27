"""Train muscle actions on actual forward branches for a deeper squat.

This is an offline policy-search stage. No optimized pose, torque, force, or
activation enters a physical rollout. A command tape is a feasibility result
only. It never counts as a trained state-feedback policy.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from data import FEET
from deep_reference import feasibility
from demonstrations import stand_state
from native_batch import NativeBatch
from physics import arms, basis, gains, independent, mj, model, tangent
from skill_search import solve_soft_qp
from validation import evaluate, score


def reference(path, m, duration, hold):
    with np.load(path, allow_pickle=False) as f:
        t = int(f["duration"])
        p = f["qpos"][: t + 1]
    if not (100 <= duration <= 800 and 50 <= hold <= 200 and p.shape == (t + 1, m.nq)):
        raise ValueError("Invalid movement")
    q = CubicSpline(np.linspace(0, 1, len(p)), p)(
        np.minimum(np.arange(duration + hold + 1) / duration, 1.0)
    )
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    d = mj.MjData(m)
    com = []
    for z in q:
        d.qpos[:] = z
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        com.append(d.subtree_com[1].copy())
    com = np.array(com)
    v = np.zeros((len(q), m.nv))
    for i in range(1, len(v) - 1):
        mj.mj_differentiatePos(m, v[i], 0.02, q[i - 1], q[i + 1])
    return q, v, com, np.gradient(com, 0.01, axis=0)


def mechanics(m, d):
    mat = arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None]
    return np.linalg.qr(mat)[0]


def initial(m, x):
    d = mj.MjData(m)
    mj.mj_setState(m, d, np.r_[0.0, x], mj.mjtState.mjSTATE_FULLPHYSICS)
    d.ctrl[:] = d.act
    mj.mj_forward(m, d)
    return d


def bounded_step(seq, basis_now, trial, probe, e, v, reg):
    """Fit derivatives using delivered probes then search all available muscles.

    In a saturated muscle the requested displacement is often not the one
    that the physics engine saw. Fit the local linear model in coordinates
    of actual excitation changes. The solution is still only a candidate,
    whose score must be measured again by a real forward rollout.
    """
    z = (trial[1:] - seq) @ basis_now / probe
    z = z.reshape(len(z), -1)
    # Ridge suppresses directions rendered nearly invisible by clipping.
    pull = np.linalg.solve(z.T @ z + 0.0025 * np.eye(z.shape[1]), z.T)
    J = (e[:, 1:] - e[:, :1]) @ pull.T / probe
    D = (v[:, 1:] - v[:, :1]) @ pull.T / probe
    H = J.T @ J
    bias = J.T @ e[:, 0]

    def obj(dw):
        delta = (dw.reshape(seq.shape) @ basis_now).ravel()
        under = np.maximum(0.0, v[:, 0] + D @ delta)
        quadratic = H @ delta
        cost = (0.5 * quadratic + bias) @ delta + 0.5 * (
            under @ under + reg * (dw @ dw)
        )
        grad = (quadratic + bias + D.T @ under).reshape(len(seq), -1)
        return cost, (grad @ basis_now.T).ravel() + reg * dw

    result = minimize(
        obj,
        np.zeros(seq.size),
        jac=True,
        method="L-BFGS-B",
        bounds=np.column_stack((-seq.ravel(), 1 - seq.ravel())),
        options={"maxiter": 90, "ftol": 1.0e-10, "maxcor": 18},
    )
    return result.x.reshape(seq.shape)


class Search:
    def __init__(
        self,
        m,
        x,
        ref,
        block,
        windows,
        threads,
        balance=False,
        bounded=False,
        spatial=False,
        ceiling=None,
    ):
        self.balance = balance
        self.bounded = bounded
        self.spatial = spatial
        self.ceiling = ceiling
        self.m, self.d = m, initial(m, x)
        self.ref = ref
        self.block = block
        self.windows = windows
        self.steps = 0
        self.feet = [m.body(f).id for f in FEET]
        if self.spatial:
            self.centres = [
                m.body(f"{name}_{s}").id
                for name in ("femur", "tibia", "calcn")
                for s in "rl"
            ]
            scratch = mj.MjData(m)
            points = []
            for q in ref[0]:
                scratch.qpos[:] = q
                mj.mj_kinematics(m, scratch)
                points.append(scratch.xpos[self.centres].copy())
            self.points = np.asarray(points)
        self.foot0 = self.d.xpos[self.feet].copy()
        self.com0 = self.d.subtree_com[1].copy()
        self.ids = independent(m)
        self.qidx = m.jnt_qposadr[self.ids]
        self.vid, _ = tangent(m)
        self.lo, self.hi = m.jnt_range[self.ids].T
        if np.max(abs(ref[0][0] - self.d.qpos)) > 1e-6:
            raise ValueError("Start from the same standing pose")
        self.size = windows * len(self.ids)
        self.tries = np.array([0.0, 0.08, 0.25, 0.55, 0.8, 1.0, 1.25])
        self.pools = {
            n: NativeBatch(m, [mj.MjData(m) for _ in range(n)], threads)
            for n in (1 + self.size, len(self.tries))
        }
        self.single = NativeBatch(m, [self.d], 1)

    def close(self):
        for p in [self.single, *self.pools.values()]:
            p.close()

    def simulate(self, actions, t):
        n = len(actions)
        pool = self.pools[n]
        m = self.m
        for d in pool.ds:
            mj.mj_copyData(d, m, self.d)
        eq = []
        iq = []
        k = 0
        for w in range(self.windows):
            loads = []
            for _ in range(self.block):
                k += 1
                loads.append(pool.integrate(actions[:, w]))
            self.steps += n * self.block
            a = min(t + k, len(self.ref[0]) - 1)
            q = np.stack([d.qpos for d in pool.ds])
            v = np.stack([d.qvel for d in pool.ds])
            c = np.stack([d.subtree_com[1] for d in pool.ds])
            for d in pool.ds:
                mj.mj_subtreeVel(m, d)
            vel = np.stack([d.subtree_linvel[1] for d in pool.ds])
            foot = np.stack([d.xpos[self.feet] for d in pool.ds]) - self.foot0
            dst = c - self.ref[2][a]
            speed = vel - self.ref[3][a]
            joints = q[:, self.qidx]
            flags = np.maximum(self.lo - joints, joints - self.hi)
            # All measurements are losses. They do not change a body's motion.
            eq.extend(
                [
                    dst / [0.007, 0.005, 0.008],
                    speed / [0.045, 0.035, 0.060],
                    (q[:, :3] - self.ref[0][a, :3]) / 0.03,
                    (q[:, 3:7] - self.ref[0][a, 3:7]) / 0.043,
                    (joints - self.ref[0][a, self.qidx]) / 0.10,
                    (v[:, self.vid] - self.ref[1][a, self.vid]) / 1.6,
                    foot.reshape(n, -1) / 0.009,
                ]
            )
            minimum = np.min(np.array(loads)[:, :, :, :2], axis=(0, 2))
            if self.balance:
                # A score for horizontal drift predicted from the COM error.
                # The approximation only ranks actual muscle-only trials.
                time_scale = np.sqrt(self.ref[2][a, 2] / np.linalg.norm(m.opt.gravity))
                eq.append((dst[:, :2] + time_scale * speed[:, :2]) / 0.004)
            if self.spatial:
                pos = np.stack([d.xpos[self.centres] for d in pool.ds])
                eq.append((pos - self.points[a]).reshape(n, -1) / 0.01)
            if self.ceiling is not None:
                # Soft cost within the upper edge of the five-mm accuracy band.
                # Neither contacts nor acceptance thresholds are changed.
                excess = 1000 * (self.com0[2] - c[:, 2]) - self.ceiling
                iq.append(excess[:, None])
            iq.extend(
                [
                    (abs(c[:, :2] - self.com0[:2]) - 0.022) / 0.002,
                    (np.linalg.norm(foot[:, :, :2], axis=-1) - 0.017) / 0.002,
                    (flags + 0.025) / 0.006,
                    (90.0 - minimum) / 35,
                ]
            )
        return np.column_stack(eq).T, np.column_stack(iq).T

    def optimize(self, seq, t, probe=0.015):
        basis_now = mechanics(self.m, self.d)
        eye = np.eye(self.size).reshape(self.size, self.windows, -1)
        U = np.clip(
            seq + np.vstack([np.zeros_like(seq)[None], eye @ basis_now.T * probe]), 0, 1
        )
        e, v = self.simulate(U, t)
        J = (e[:, 1:] - e[:, :1]) / probe
        D = (v[:, 1:] - v[:, :1]) / probe
        reg = 2.5
        if self.bounded:
            step = bounded_step(seq, basis_now, U, probe, e, v, reg)
        else:
            C = J.T @ J + np.eye(self.size) * reg
            step = solve_soft_qp(C, J.T @ e[:, 0], v[:, 0], D, 1.0)
            step = step.reshape(self.windows, -1) @ basis_now.T
        step *= min(1.0, 0.45 / max(1e-8, abs(step).max()))
        cand = np.clip(seq + self.tries[:, None, None] * step, 0, 1)
        e, v = self.simulate(cand, t)
        cost = (
            (e**2).sum(0)
            + (np.maximum(v, 0) ** 2).sum(0)
            + reg * ((cand - seq) ** 2).sum((1, 2))
        )
        j = int(cost.argmin())
        return cand[j], float(self.tries[j]), float(cost[j] ** 0.5)

    def execute(self, u):
        loads = self.single.integrate(u[None])
        self.steps += 1
        q = self.d.qpos[self.qidx]
        drift = (self.com0 - self.d.subtree_com[1]) * 1000
        foot = (
            np.linalg.norm(
                self.d.xpos[self.feet, :2] - self.foot0[:, :2], axis=-1
            ).max()
            * 1000
        )
        return np.r_[
            drift,
            foot,
            np.degrees(np.minimum(q - self.lo, self.hi - q).min()),
            loads[0, :, :2].min(),
        ]


def initial_guess(m, ref, x, block, windows, shear=False):
    """Offline inverse dynamics initializes the optimizer, not a policy label."""
    from scipy.ndimage import gaussian_filter1d

    q, v = ref[:2]
    a = np.gradient(v, 0.01, axis=0)
    base = x[-m.na :]
    act = np.array(
        [
            feasibility(m, s, t, f, prior=base, shear=shear)
            for s, t, f in zip(q, v, a, strict=True)
        ]
    )
    act = gaussian_filter1d(act, 2, axis=0, mode="nearest")
    act[0] = base
    diff = np.diff(act, axis=0)
    mult = 0.5 + 1.5 * act[:-1]
    tau = np.where(
        diff >= 0, m.actuator_dynprm[:, 0] * mult, m.actuator_dynprm[:, 1] / mult
    )
    guess = np.clip(act[:-1] + diff / (1 - (1 - m.opt.timestep / tau) ** 5), 0, 1)
    count = (len(guess) + block - 1) // block + windows
    return (
        np.pad(guess, ((0, block * count - len(guess)), (0, 0)), mode="edge")
        .reshape(count, block, m.nu)
        .mean(1)
    )


def train(
    web,
    ref,
    out,
    duration,
    hold,
    block,
    windows,
    iterations,
    threads,
    cap,
    inverse=False,
    refresh=False,
    balance=False,
    shear=False,
    bounded=False,
    spatial=False,
    precision=False,
):
    torch_config()
    m = model()
    r = reference(ref, m, duration, hold)
    with np.load(web) as a:
        x = stand_state(m, a)
    if (refresh or shear) and not inverse:
        raise ValueError("A refreshed proposal needs inverse dynamics")
    with np.load(ref, allow_pickle=False) as f:
        goal = float(f["goal"]) if "goal" in f else 400.0
    solver = Search(
        m,
        x,
        r,
        block,
        windows,
        threads,
        balance,
        bounded,
        spatial,
        goal + 4.0 if precision else None,
    )
    out.mkdir(exist_ok=False, parents=True)
    cfg = {
        "duration": duration,
        "hold": hold,
        "block": block,
        "windows": windows,
        "iterations": iterations,
        "goal": goal,
        "threads": threads,
        "cap": cap,
        "inverse": inverse,
        "refresh": refresh,
        "balance": balance,
        "shear": shear,
        "bounded": bounded,
        "spatial": spatial,
        "precision": precision,
        "source": hashlib.sha256(ref.read_bytes()).hexdigest(),
        "initial": hashlib.sha256(x.tobytes()).hexdigest(),
        "mujoco": mj.__version__,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    begin = time.monotonic()
    sequence = np.tile(x[-m.na :], (windows, 1))
    if inverse:
        proposals = initial_guess(m, r, x, block, windows, shear)
        sequence = proposals[:windows].copy()
    sent = []
    metrics = []
    try:
        for t in range(0, duration + hold, block):
            for _ in range(iterations):
                sequence, alpha, cost = solver.optimize(sequence, t)
            for _ in range(min(block, duration + hold - t)):
                u = sequence[0].copy()
                sent.append(u)
                metrics.append(solver.execute(u))
            tail = sequence[-1]
            if inverse:
                k = t // block + windows
                tail = (
                    proposals[k]
                    if refresh
                    else (tail + proposals[k] - proposals[k - 1]).clip(0, 1)
                )
            sequence = np.concatenate([sequence[1:], tail[None]])
            k = len(sent)
            y = np.array(metrics)
            if t // block % 4 == 0 or k == duration + hold:
                print(
                    k,
                    round(time.monotonic() - begin, 2),
                    solver.steps,
                    "actual",
                    y[-1, :4].round(1),
                    "target",
                    round((r[2][0] - r[2][k])[2] * 1000, 1),
                    "margin,Fz",
                    y[:, 4:].min(0).round(2),
                    "alpha",
                    alpha,
                    "cost",
                    round(cost, 2),
                    flush=True,
                )
            if (
                max(abs(y[-1, :2])) > 95
                or y[-1, 3] > 100
                or y[-1, 2] > 500
                or (cap and k >= cap)
            ):
                break
    finally:
        solver.close()
    np.savez(out / "search.npz", u=sent, metrics=metrics)
    trace = (
        evaluate(
            {"initial": x, "period": duration + hold}, lambda d, x, i: sent[i], 1, m
        )
        if len(sent) == duration + hold
        else None
    )
    result = {
        "ticks": len(sent),
        "steps": solver.steps,
        "peak": float(y[:, 2].max()),
        "seconds": time.monotonic() - begin,
    }
    if trace is not None:
        np.savez_compressed(out / "physical.npz", **trace)
        result["audit"] = score(trace, goal)
    print(result, flush=True)
    (out / "result.json").write_text(
        json.dumps(result, indent=2, default=lambda x: x.item())
    )


def torch_config():
    import torch

    torch.set_num_threads(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["web", "ref", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--inverse", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--balance", action="store_true")
    p.add_argument("--shear", action="store_true")
    p.add_argument("--bounded", action="store_true")
    p.add_argument("--spatial", action="store_true")
    p.add_argument("--precision", action="store_true")
    for k, v in {
        "duration": 400,
        "hold": 61,
        "block": 4,
        "windows": 3,
        "iterations": 2,
        "threads": 7,
        "cap": 0,
    }.items():
        p.add_argument("--" + k, type=int, default=v)
    train(**vars(p.parse_args()))
