"""Refine a complete, physically safe attempt using measured trajectory derivatives.

This is an offline search tool. Its candidates must pass serial simulation
before a separate feedback network may be trained. There is no runtime policy
loader for local linearizations or for unaccepted trajectories.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import basis, mj, model, tangent
from motionlab.data.feedback import estimate_transition, features, measure_responses
from motionlab.data.search import reference
from motionlab.evaluation.replay import cycles, write_csv
from motionlab.evaluation.validation import evaluate


def load_attempt(web, path):
    m = model()
    with np.load(web, allow_pickle=False) as f:
        x = stand_state(m, f)
    with np.load(path / "serial.npz", allow_pickle=False) as f:
        run = dict(f)
    cfg = json.loads((path / "config.json").read_text())
    if (
        cfg["mujoco"] != mj.__version__
        or cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest()
        or not np.array_equal(run["states"][0], x)
        or int(run["period"]) != cfg["duration"] + cfg["hold"]
        or len(run["u"]) != cfg["prefix_ticks"] + int(run["period"])
    ):
        raise ValueError("Unmatched trial")
    return m, x, run, cfg


def measure(web, attempt, out, threads):
    m, x, run, cfg = load_attempt(web, attempt)
    out.mkdir(parents=True, exist_ok=False)
    data, info = measure_responses(
        m, x, run, cfg["block"], 5, 0.001, threads, cfg["goal"], True, optimization=True
    )
    if set(data) != {"X", "Y", "B", "Z", "ticks"}:
        raise ValueError("Optimization data must contain only derivatives and cadence")
    np.savez(out / "response.npz", **data)
    (out / "measurement.json").write_text(json.dumps(info, indent=2))
    print(info, flush=True)


def geometry(m, d, direct, *, balance=False):
    """Height measurements and d(height) / d(normalized pose) on a scratch body."""
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    ids = [m.body(f"{name}_{s}").id for name in ("femur", "tibia") for s in "rl"]
    y = np.r_[d.subtree_com[1, 2], d.xpos[ids[:2], 2] - d.xpos[ids[2:], 2]]
    if not direct:
        return y
    j = np.zeros((3, m.nv))
    mj.mj_jacSubtreeCom(m, d, j, 1)
    jac = [j[2].copy()]
    horizontal = j[:2].copy()
    for i in range(2):
        mj.mj_jacBody(m, d, j, None, ids[i])
        line = j[2].copy()
        mj.mj_jacBody(m, d, j, None, ids[i + 2])
        jac.append(line - j[2])
    # The network encodes a free root as 3 coordinates and 4 quaternion
    # components. The geometric Jacobian uses the 6D tangent instead.
    _, q = tangent(m)
    delta = np.eye(len(q))[np.r_[0:3, 4 : len(q)]]
    delta[3:6] = 0
    v = np.empty(m.nv)
    for k in range(3, 7):
        p = d.qpos.copy()
        p[k] += 1.0e-7
        p[3:7] /= np.linalg.norm(p[3:7])
        mj.mj_differentiatePos(m, v, 1.0e-7, d.qpos, p)
        delta[3:6, k] = v[3:6]
    scales = features(m)[1]
    reduced = basis(m, d)
    gradient = (np.array(jac) @ reduced @ delta) * scales[: len(q)]
    if not balance:
        return y, gradient
    tangent_xy = horizontal @ reduced
    pose = tangent_xy @ delta * scales[: len(q)]
    rate = tangent_xy * scales[len(q) :]
    interval = np.sqrt(y[0] / np.linalg.norm(m.opt.gravity))
    # Project a horizontal deviation using the same time scale as deep_search.
    # At zero displacement both terms are identically zero.
    stabilizer = np.block([[pose, np.zeros_like(rate)], [pose, interval * rate]])
    return y, gradient, stabilizer


def objectives(m, run, ref, times, n, *, balance=False, band=None):
    d = mj.MjData(m)
    limits = np.array([0.0025, 0.005, 0.005])
    J = np.zeros((len(times), 7 if balance else 3, n))
    errors = np.zeros(J.shape[:2])
    d.qpos[:] = ref[0]
    initial = geometry(m, d, False)
    for i, t in enumerate(times):
        d.qpos[:] = ref[t]
        goal = geometry(m, d, False)
        d.qpos[:] = run["states"][t - int(run["period"]) - 1, : m.nq]
        observed, slope, *extra = geometry(m, d, True, balance=balance)
        if balance:
            J[i, 3:, : extra[0].shape[1]] = extra[0] / 0.004
        if band is None or (initial[0] - min(goal[0], observed[0])) * 1000 >= band:
            J[i, :3, : slope.shape[1]] = slope / limits[:, None]
            errors[i, :3] = (observed - goal) / limits
    return J, errors


def backward(A, B, J, residual, action_cost=30.0):
    """Finite-horizon affine least squares, using row dynamics dx' = dx A + du B.

    The linear term moves the candidate. The quadratic term uses the same
    measured-state cost and excitation cost as deep_feedback.local_policy.
    Both terms are derived from the recorded rollouts and used only in search.
    """
    h, k, n = B.shape
    if (
        A.shape != (h, n, n)
        or J.shape != (h, residual.shape[1], n)
        or len(residual) != h
        or action_cost <= 0
    ):
        raise ValueError("Inconsistent transitions and task losses")
    Q = np.eye(n)
    Q[-k:, -k:] *= 0.02
    R = action_cost * np.eye(k)
    P = np.zeros((n, n))
    g = np.zeros(n)
    gains = np.zeros((h, k, n))
    steps = np.zeros((h, k))
    for i in reversed(range(h)):
        P += Q + J[i].T @ J[i]
        g += J[i].T @ residual[i]
        D = B[i] @ P
        result = -np.linalg.solve(
            R + D @ B[i].T, np.column_stack((D @ A[i].T, B[i] @ g))
        )
        K = gains[i] = result[:, :n]
        steps[i] = result[:, n]
        closed = A[i].T + B[i].T @ K
        g = closed.T @ g
        P = closed.T @ P @ closed + K.T @ R @ K
        P = (P + P.T) * 0.5
    return gains, steps


def rollout(m, x, run, data, direction, alpha):
    """One actual forward line-search attempt, with a physically replayed prefix."""
    K, step = direction
    ids, scale = features(m)
    period = int(run["period"])
    offset = len(run["u"]) - period
    rep = len(run["u"]) // period
    times = np.r_[0, np.cumsum(data["ticks"])[:-1]] + offset
    tick = 0
    i = 0
    current = None

    def trial(d, state, local):
        nonlocal tick, i, current
        if tick < offset:
            current = run["u"][tick]
        elif i < len(times) and tick == times[i]:
            error = state - run["states"][tick]
            Z = data["Z"][i]
            dx = np.r_[error[ids] / scale, error[-m.nu :] @ Z / 0.18]
            change = alpha * step[i] + K[i] @ dx
            current = np.clip(run["u"][tick] + Z @ change, 0.0, 1.0)
            i += 1
        tick += 1
        return current

    return evaluate({"initial": x, "period": period}, trial, rep, m)


def solve(web, attempt, measurements, reference_file, out, stability=False):
    m, x, run, cfg = load_attempt(web, attempt)
    info = json.loads((measurements / "measurement.json").read_text())
    if (
        hashlib.sha256(run["u"].tobytes()).hexdigest() != info["actions"]
        or hashlib.sha256(reference_file.read_bytes()).hexdigest() != cfg["source"]
        or info["initial"] != cfg["initial"]
        or info["mujoco"] != mj.__version__
    ):
        raise ValueError("Wrong measurements, reference or environment")
    with np.load(measurements / "response.npz", allow_pickle=False) as f:
        data = dict(f)
    ticks = np.cumsum(data["ticks"])
    if ticks[-1] != int(run["period"]) or len(ticks) != len(data["B"]):
        raise ValueError("Incomplete physical measurement")
    out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic()
    ref = reference(reference_file, m, cfg["duration"], cfg["hold"])[0]
    A = estimate_transition(data["X"], data["Y"], 1e-8, False)
    B = data["B"]
    reports = []
    best = None
    progress = []
    variants = [
        ("both", [0, 1, 2]),
        ("depth", [0]),
        ("hips", [1, 2]),
        ("none", []),
    ]
    if stability:
        variants = [
            ("balanced_band", list(range(7))),
            ("balanced", list(range(7))),
            ("band", [0, 1, 2]),
        ]
    for name, columns in variants:
        J, residual = objectives(
            m,
            run,
            ref,
            ticks,
            A.shape[-1],
            balance=name.startswith("balanced"),
            band=cfg["goal"] if name.endswith("band") else None,
        )
        direction = backward(A, B, J[:, columns, :], residual[:, columns])
        for fraction in [1.0, 0.5, 1.5, 0.25, 0.75, 0.125, 0.0]:
            trace = rollout(m, x, run, data, direction, fraction)
            n = len(trace["u"])
            report = cycles(m, trace, cfg["goal"])
            last = report[-1]
            if len(report) != info["reps"] or not all(r["pass"] for r in report[:-1]):
                raise ValueError("Verified prefix not reproduced")
            if (fraction == 0 or name == "none") and (
                not np.array_equal(run["u"], trace["u"])
                or not np.array_equal(run["states"], trace["states"])
            ):
                raise ValueError(
                    "Zero update must exactly reproduce the starting movement"
                )
            valid = all(r["pass"] and r["hips_below_knees"] for r in report)
            reports.append(
                {
                    "loss": name,
                    "fraction": fraction,
                    "accepted": int(valid),
                    "measurement_steps": info["steps"],
                    "search_steps": n,
                    **last,
                }
            )
            print(
                name,
                fraction,
                int(valid),
                round(last["physical_prefix_peak_mm"], 3),
                last["hip_minus_knee_R_mm"],
                last["hip_minus_knee_L_mm"],
                last["first_failure"],
                flush=True,
            )
            if valid:
                # Prefer a large margin to either edge and the hip-height threshold.
                margin = min(
                    last["physical_prefix_peak_mm"] - cfg["goal"],
                    cfg["goal"] + 5 - last["physical_prefix_peak_mm"],
                    -last["hip_minus_knee_R_mm"],
                    -last["hip_minus_knee_L_mm"],
                )
                if best is None or margin > best[0]:
                    best = (margin, name, fraction, trace)
            progress.append(n)
        write_csv(out / "attempts.csv", reports)
    summary = {
        "accepted": best is not None,
        "measurement_steps": info["steps"],
        "search_steps": sum(progress),
        "seconds": time.monotonic() - start,
        "attempt_hash": info["actions"],
        "verification_steps": 0,
    }
    if best is not None:
        _, name, fraction, chosen = best
        commands = iter(chosen["u"])
        actual = evaluate(
            {"initial": x, "period": info["period"]},
            lambda *_: next(commands),
            info["reps"],
            m,
        )
        checks = cycles(m, actual, cfg["goal"])
        if not np.array_equal(actual["states"], chosen["states"]) or not all(
            r["pass"] and r["hips_below_knees"] for r in checks
        ):
            raise ValueError(
                "Updated muscle commands did not survive independent replay"
            )
        summary.update(
            loss=name, fraction=fraction, verification_steps=len(actual["u"])
        )
        np.savez_compressed(out / "serial.npz", **actual)
        write_csv(out / "verified.csv", checks)
    (out / "result.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("measure")
    for k in ("web", "attempt", "out"):
        a.add_argument(k, type=Path)
    a.add_argument("--threads", type=int, default=4)
    b = sub.add_parser("solve")
    b.add_argument("--stability", action="store_true")
    for k in ("web", "attempt", "measurements", "reference_file", "out"):
        b.add_argument(k, type=Path)
    opts = vars(p.parse_args())
    if opts.pop("mode") == "measure":
        measure(**opts)
    else:
        solve(**opts)


if __name__ == "__main__":
    main()
