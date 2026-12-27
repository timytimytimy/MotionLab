"""Training-only, verified teacher examples. Student evaluation never imports the teacher."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from environment import PERIOD, Sensors
from native_batch import NativeBatch
from physics import mj, model
from validation import score


def stand_state(m, web):
    return np.r_[web["stand"], np.zeros(m.nv), web["activation"]]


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


def lateral_pushes(ids, steps, seed):
    """Training disturbances in N. No vertical, assistive or state-conditioned term."""
    pushes = np.zeros((steps, len(ids), 2))
    for j, idx in enumerate(ids):
        if idx == 0:
            continue
        rng = np.random.default_rng([seed, int(idx), 4102])
        for start in range(0, steps, 40):
            t = start + rng.integers(2, 26)
            angle = rng.uniform(0, 2 * np.pi)
            pushes[t : t + 8, j] = rng.uniform(10, 55) * np.array(
                [np.cos(angle), np.sin(angle)]
            )
    return pushes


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


def student_windows(ids, steps, seed):
    """Reserve short student segments before simulating. Episode zero stays clean."""
    mask = np.zeros((steps, len(ids)), bool)
    for j, idx in enumerate(ids):
        if idx == 0:
            continue
        rng = np.random.default_rng([seed, int(idx), 994])
        for block in range(0, steps, PERIOD):
            for start in range(block, block + PERIOD - 40, 55):
                t = start + rng.integers(0, 13)
                mask[t : t + rng.integers(12, 31), j] = True
    return mask


def generate(
    teacher,
    web,
    out,
    episodes=128,
    seed=719,
    threads=8,
    cycles=2,
    push=False,
    student=None,
):
    if episodes < 1 or threads < 1 or cycles != 2:
        raise ValueError("Generate positive batches of paired repetitions")
    # Only the data generator needs the previously trained policy's implementation.
    from kit_student import act

    learner = None
    if student is not None:
        import torch

        from imitate import load_net
        from native_batch import _library

        _library()
        torch.set_num_threads(1)
        learner = load_net(student)
        learner.requires_grad_(False)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(teacher, allow_pickle=False) as data:
        p = dict(data)
    if int(p["period"]) != PERIOD:
        raise ValueError("Teacher period")
    m = model()
    with np.load(web, allow_pickle=False) as data:
        initial = stand_state(m, data)
    goal = 120

    def label(x, contact, t):
        u = np.stack([act(p, row, (t % PERIOD) / PERIOD) for row in x])
        if learner is not None:
            proposing = windows[t]
            if proposing.any():
                batch = torch.from_numpy(
                    np.column_stack((x, contact))[proposing]
                ).float()
                u[proposing] = learner(batch).clamp(0, 1).numpy()
        return u

    info = {
        "mujoco": mj.__version__,
        "goal": goal,
        "episodes": episodes,
        "seed": seed,
        "cycles": cycles,
        "threads": threads,
        "push": push,
        "aggregate": learner is not None,
        "teacher_sha256": hashlib.sha256(teacher.read_bytes()).hexdigest(),
        "student_sha256": hashlib.sha256(student.read_bytes()).hexdigest()
        if student
        else None,
    }
    accepted = []
    for start in range(0, episodes + 1, 32):
        ids = np.arange(start, min(start + 32, episodes + 1))
        windows = (
            student_windows(ids, cycles * PERIOD, seed)
            if learner is not None
            else np.zeros((cycles * PERIOD, len(ids)), bool)
        )
        noise = excitation_noise(ids, cycles * PERIOD, seed)
        forces = lateral_pushes(ids, cycles * PERIOD, seed) if push else None
        r = rollout(m, initial, label, noise, threads, pushes=forces)
        passed = judge(r, goal)
        if start == 0 and not passed[0].all():
            raise RuntimeError("Nominal teacher must pass with current initial state")
        for i, j in zip(*np.nonzero(passed), strict=True):
            span = slice(j * PERIOD, (j + 1) * PERIOD)
            accepted.append((ids[i], j))
            np.savez(
                out / f"{ids[i]}-{j}.npz",
                x=r["states"][span, i].astype("f"),
                # Store no student action as a label, even for a successful episode.
                u=np.where(windows[span, i, None], np.nan, r["action"][span, i]).astype(
                    "f"
                ),
                contact=r["contact"][span, i].astype("f"),
            )
        print(
            "verified",
            len(accepted),
            "periods from",
            ids[-1] + 1,
            "episodes",
            flush=True,
        )
    info["accepted"] = np.asarray(accepted).tolist()
    np.save(out / "initial.npy", initial)
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    print(
        "complete",
        info["episodes"] * cycles * PERIOD + cycles * PERIOD,
        "control steps",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("teacher", "web", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=719)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--student", type=Path)
    generate(**vars(parser.parse_args()))
