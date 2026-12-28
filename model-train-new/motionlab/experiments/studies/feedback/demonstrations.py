"""Training-only, verified teacher examples. Student evaluation never imports the teacher."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj, model
from motionlab.experiments.studies._shared.demonstration import (
    excitation_noise,
    judge,
    rollout,
)
from motionlab.experiments.studies._shared.environment import PERIOD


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

        from motionlab.experiments.studies._shared.feedback import load_net
        from motionlab.infra.native_batch import _library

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
