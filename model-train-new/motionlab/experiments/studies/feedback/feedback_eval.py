"""Run a saved muscle network on the original, independent 500 Hz evaluator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import mj, model
from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.demonstration import (
    excitation_noise,
    judge,
    rollout,
)
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.feedback import load_net, test
from motionlab.experiments.studies._shared.tracking import save
from motionlab.experiments.studies.feedback.demonstrations import lateral_pushes
from motionlab.experiments.studies.feedback.imitate import result


@torch.no_grad()
def noise_trials(m, initial, net, ids, seed, threads, *, playback=None, push=False):
    def action(x, contact, t):
        if playback is not None:
            # Negative control only. Ignore all sensory feedback after reset.
            return np.broadcast_to(playback[t], (len(x), m.nu))
        obs = torch.from_numpy(np.column_stack((x, contact))).float()
        return net(obs).clamp(0, 1).numpy()

    if push:
        noise = np.zeros((PERIOD, len(ids), m.nu))
        forces = lateral_pushes(ids, PERIOD, seed)
    else:
        noise = excitation_noise(ids, PERIOD, seed)
        forces = None
    run = rollout(m, initial, action, noise, threads, pushes=forces)
    good = judge(run, 120)[:, 0]
    for j, idx in enumerate(ids):
        h = run["metrics"][:, j]
        yield {
            "case": int(idx),
            "passed": int(good[j]),
            "max_horizontal_mm": abs(h[:, :2]).max(),
            "peak_mm": h[:, 2].max(),
            "end_mm": h[-1, 2],
            "foot_mm": h[:, 3].max(),
        }


def verify(m, initial, path, out, replications=3):
    out.mkdir(parents=True, exist_ok=True)
    net = load_net(path)
    r = test(m, initial, net, replications)
    row = result(r)
    cycles = score(r, 120)
    single = {
        k: v[: PERIOD + int(k == "states")] if np.ndim(v) else v for k, v in r.items()
    }
    with_path = path.with_suffix(".npz")
    if with_path.exists():
        with np.load(with_path, allow_pickle=False) as trained:
            for key, value in single.items():
                np.testing.assert_array_equal(value, trained[key])
    np.savez_compressed(out / "solo.npz", **single)
    np.savez_compressed(out / "continuous.npz", **r)
    prefix = next(
        (i for i, cycle in enumerate(cycles) if not cycle["passed"]), len(cycles)
    )
    details = {
        "requested_reps": replications,
        "continuous_passes": prefix,
        "mujoco": mj.__version__,
        "n_parameters": sum(p.numel() for p in net.parameters()),
        "first": cycles[0],
        "max_hold_error_mm": abs(single["metrics"][-50:, 2]).max(),
        "checked_cycles": cycles,
        "valid_ms": row["valid_ms"],
        "event": row["event"],
    }
    (out / "verified.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2)
    )
    return net, details


def check(
    weights, web, out, count=32, seed=52273, threads=8, contrast=False, stress=0, reps=3
):
    if stress < 0 or count < 0 or threads < 1 or (contrast and not count):
        raise ValueError("Expected a positive thread count and valid trial budget")
    if count or stress:
        from motionlab.infra.native_batch import _library

        _library()
    torch.set_num_threads(1)
    m = model()
    with np.load(web, allow_pickle=False) as w:
        initial = stand_state(m, w)
    net, details = verify(m, initial, weights, out, replications=reps)
    if contrast:
        with np.load(out / "solo.npz", allow_pickle=False) as nominal:
            if not details["first"]["passed"]:
                raise ValueError(
                    "Feedback comparison requires a complete nominal repetition"
                )
            playback = nominal["u"]
        control = next(noise_trials(m, initial, net, [0], seed, 1, playback=playback))
        if (
            not control["passed"]
            or abs(control["peak_mm"] - details["first"]["depth_mm"]) > 1e-8
        ):
            raise RuntimeError(
                "Undisturbed replay must reproduce the nominal repetition"
            )
    rows = []
    fixed = []
    for start in range(1, count + 1, 32):
        ids = np.arange(start, min(count + 1, start + 32))
        if contrast:
            fixed.extend(
                noise_trials(m, initial, net, ids, seed, threads, playback=playback)
            )
        rows.extend(noise_trials(m, initial, net, ids, seed, threads))
    if rows:
        save(out / "trials.csv", rows)
    pushed = []
    for start in range(1, stress + 1, 32):
        ids = np.arange(start, min(stress + 1, start + 32))
        pushed.extend(noise_trials(m, initial, net, ids, seed, threads, push=True))
    if pushed:
        save(out / "stress.csv", pushed)
        print("Horizontal pushes only", sum(r["passed"] for r in pushed), len(pushed))
    if fixed:
        save(out / "playback.csv", fixed)
        print("Open-loop", sum(r["passed"] for r in fixed), len(fixed))
    (out / "trials.json").write_text(
        json.dumps(
            {"count": count, "seed": seed, "contrast": contrast, "stress": stress},
            indent=2,
        )
    )
    print(
        weights,
        details["first"]["passed"],
        details["first"]["depth_mm"],
        details["valid_ms"],
        sum(r["passed"] for r in rows),
        len(rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "web", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--count", type=int, default=32)
    p.add_argument("--seed", type=int, default=52273)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--contrast",
        action="store_true",
        help="Also test blind playback of nominal excitations",
    )
    p.add_argument(
        "--stress",
        type=int,
        default=0,
        help="Separate horizontal disturbance trials, no excitation noise",
    )
    p.add_argument(
        "--reps",
        type=int,
        default=3,
        help="Uninterrupted repetitions in the nominal test",
    )
    check(**vars(p.parse_args()))
