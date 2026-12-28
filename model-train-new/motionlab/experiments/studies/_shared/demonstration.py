"""Demonstration utilities shared by archived studies."""

from dataclasses import dataclass

import numpy as np

from motionlab.body.physics import mj
from motionlab.data.sensors import Sensors
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.infra.native_batch import NativeBatch


def excitation_noise(ids, steps, seed):
    """Random excitation errors. Each independent run has a private stream."""
    out = np.zeros((steps, len(ids), 354))
    for j, idx in enumerate(ids):
        if idx == 0:
            continue
        # Alternate uncorrelated errors and short bursts at different scales.
        rng = np.random.default_rng([seed, int(idx)])
        stride, scale = ((1, 0.005), (1, 0.015), (5, 0.003), (5, 0.007))[(idx - 1) % 4]
        e = rng.normal(0, scale, ((steps + stride - 1) // stride, 354))
        out[:, j] = np.repeat(e, stride, axis=0)[:steps]
    return out


@dataclass(frozen=True)
class BranchPoint:
    """A physical prefix and its last completed contact window for training."""

    data: object
    load: np.ndarray


def rollout(
    m,
    initial,
    policy,
    noise,
    threads,
    *,
    pushes=None,
    branch=None,
    save_end=False,
    training_prefix=False,
):
    """No resets after initialization. Record the policy before adding excitation errors."""
    steps, n, nu = noise.shape
    if (
        nu != m.nu
        or steps < 1
        or (branch is None and steps % PERIOD and not training_prefix)
    ):
        raise ValueError("Expected whole periods and one excitation per muscle")
    if save_end and n != 1:
        raise ValueError("Cache only an unambiguous single prefix")
    sensors = Sensors(m, initial[: m.nq])
    leg = [
        m.joint(name + "_" + side).qposadr[0]
        for side in "rl"
        for name in ("hip_flexion", "knee_angle", "ankle_angle")
    ]
    if pushes is not None and pushes.shape != (steps, n, 2):
        raise ValueError("Only explicit horizontal disturbances are supported")
    pelvis = m.body("sacrum").id
    ds = [mj.MjData(m) for _ in range(n)]
    if branch is not None:
        if branch.data.model is not m or branch.load.shape != (2,):
            raise ValueError("The physical prefix and current model must agree")
        for d in ds:
            mj.mj_copyData(d, m, branch.data)
        first = branch.load.copy()
    else:
        for d in ds:
            mj.mj_setState(m, d, np.r_[0.0, initial], mj.mjtState.mjSTATE_FULLPHYSICS)
            d.ctrl[:] = d.act
            mj.mj_forward(m, d)
        first = sensors.initial_contact(ds[0])
    states = np.empty((steps + 1, n, len(initial)))
    states[0] = initial if branch is None else np.r_[ds[0].qpos, ds[0].qvel, ds[0].act]
    loads = np.empty((steps, n, 5, 3))
    metrics = np.empty((steps, n, 4))
    joints = np.empty((steps, n, 6))
    labels = np.empty_like(noise)
    batch = NativeBatch(m, ds, threads)
    try:
        for t in range(steps):
            contact = loads[t - 1, :, :, :2].mean(1) if t else np.tile(first, (n, 1))
            labels[t] = policy(states[t], contact, t)
            if not (
                np.isfinite(labels[t]).all()
                and labels[t].min() >= 0
                and labels[t].max() <= 1
            ):
                raise ValueError("Invalid policy output")
            if pushes is not None:
                for d, force in zip(ds, pushes[t], strict=True):
                    d.xfrc_applied[pelvis, :2] = force
            loads[t] = batch.integrate((labels[t] + noise[t]).clip(0, 1))
            s = sensors.read(ds)
            states[t + 1] = np.column_stack([s["q"], s["dq"], s["act"]])
            metrics[t] = np.column_stack(
                [-s["xy"], s["depth"], np.linalg.norm(s["foot"], axis=2).max(1)]
            )
            joints[t] = np.degrees(s["q"][:, leg])
    finally:
        batch.close()
    contact = np.concatenate([np.tile(first, (1, n, 1)), loads[:-1, :, :, :2].mean(2)])
    result = {
        "states": states,
        "action": labels,
        "metrics": metrics,
        "joints": joints,
        "loads": loads,
        "contact": contact,
    }
    if save_end:
        result["end"] = BranchPoint(ds[0], loads[-1, 0, :, :2].mean(0))
    return result


def judge(r, goal, *, period=PERIOD):
    """Same pass conditions as validation.score. Never count a cycle after failure."""
    nsteps, n = r["metrics"].shape[:2]
    good = np.zeros((n, nsteps // period), bool)
    for i in range(n):
        trial = {k: r[k][:, i] for k in ("metrics", "loads", "joints")}
        # Extra diagnostics are collected in the independent scalar evaluator only.
        for k in ("excess_deg", "coupled_deg", "coupled_mm"):
            trial[k] = np.full(nsteps, np.nan)
        valid = score(dict(trial, period=period), goal)
        for j, row in enumerate(valid):
            if not row["passed"]:
                break
            good[i, j] = True
    return good
