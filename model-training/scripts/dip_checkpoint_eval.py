"""Noise-free paired PPO evaluation on one physical batch, without selecting a winner."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dip_backend import make_env
from dip_batch import Batch
from dip_batch_task import Support, VectorDip
from dip_train import TEST, actor_weights


def probes():
    # Historical tests are a regression set. The second panel never supplies
    # gradients. Report both push directions for each magnitude and onset.
    return (
        [("regression", 40, f, t) for f, t in TEST]
        + [
            ("paired", 40, s * f, t)
            for t in (180, 380)
            for f in (4, 8, 12, 16)
            for s in (-1, 1)
        ]
        + [("transfer", depth, 0, 200) for depth in (80, 120)]
    )


def checkpoints(path):
    yield 0, path / "initial.zip"
    for line in (path / "updates.jsonl").read_text().splitlines():
        entry = json.loads(line)
        yield entry["trained"], path / f"policy-{entry['round']}.zip"


def run(a):
    from stable_baselines3 import PPO

    torch.set_num_threads(1)
    decoder = a.folders[0] / "decoder.npz"
    if any(
        (folder / "decoder.npz").read_bytes() != decoder.read_bytes()
        for folder in a.folders
    ):
        raise ValueError("comparison needs the same excitation basis")
    env = make_env(decoder, backend="cpu", reward_mode="A")
    env.reset(seed=7)
    entries = []
    weights = []
    for folder in a.folders:
        saved = list(checkpoints(folder))
        if a.depth_grid:
            saved = [saved[0], saved[-1]]
        for steps, file in saved:
            policy = PPO.load(file, device="cpu")
            if policy.num_timesteps != steps:
                raise ValueError("invalid checkpoint step count")
            weights.append(actor_weights(policy)[:2])
            entries.append((folder.name, steps))
    jobs = probes()
    if a.depth_grid:
        # Exploratory curriculum probes, kept separate from the fixed panels.
        jobs = [("grid", d, 0, 200) for d in (*range(40, 61), 70, 80, 120)]
    count = len(jobs)
    b = Batch(
        env, len(entries) * count, a.geometry, a.muscle, "cuda", support_factory=Support
    )
    w = VectorDip(b, env, True)
    w.goal = b.put([d / 1000 for _, d, _, _ in jobs] * len(entries))
    obs = w.reset()
    matrices, biases = [
        torch.as_tensor(np.stack(xs), device=b.device)
        for xs in zip(*weights, strict=True)
    ]
    pushes = b.put(
        [
            [f if t <= k * 10 < t + 50 else 0 for _, _, f, t in jobs] * len(entries)
            for k in range(w.horizon)
        ]
    )
    history = []
    with torch.no_grad():
        for k in range(w.horizon):
            action = (
                obs.view(len(entries), count, -1) @ matrices.mT + biases[:, None]
            ).flatten(0, 1)
            obs, _, end, cut, success = w.step(action, pushes[k])
            history.append(
                torch.stack(
                    [
                        end | cut,
                        w.invalid,
                        success,
                        cut,
                        w.bottom,
                        w.lock,
                        w.peak * 1000,
                        w.drop * 1000,
                        w.dx * 1000,
                        w.vx,
                        *action.T,
                    ],
                    dim=1,
                )
            )
            if w.done.all().item():
                break
            for name, initial in zip(b.state[:6], b.init, strict=True):
                x = getattr(b, name)
                x.copy_(torch.where(w.done[:, None], initial, x))
            b.errors.masked_fill_(w.done[:, None], 0.0)
    data = torch.stack(history).cpu().numpy()
    rows = []
    for i, series in enumerate(data.transpose(1, 0, 2)):
        arm, steps = entries[i // count]
        panel, depth, force, onset = jobs[i % count]
        stop = int(np.flatnonzero(series[:, 0])[0])
        _, invalid, success, cut, _bottom, _, peak = series[stop, :7]
        valid = series[: stop + 1 - int(invalid)]
        # Exclude post-terminal padding and never interpret an invalid window as motion.
        series[len(valid) :] = 0.0
        rows.append(
            {
                "arm": arm,
                "trained": steps,
                "panel": panel,
                "goal_mm": depth,
                "force_N": force,
                "start_ms": onset,
                "steps": stop + 1,
                "valid": not invalid,
                "success": bool(success),
                "cut": bool(cut),
                "reached": bool(len(valid) and valid[-1, 4]),
                "peak_mm": float(peak),
                "lock": int(valid[:, 5].max(initial=0)),
                "drift_mm": float(abs(valid[:, 8]).max(initial=0)),
            }
        )
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    np.savez_compressed(
        a.out / "traces.npz",
        traces=data[:, :, 4:],
        columns=[
            "bottom",
            "lock",
            "peak_mm",
            "drop_mm",
            "dx_mm",
            "vx_m_s",
            "a0",
            "a1",
            "a2",
            "a3",
        ],
    )
    for arm, steps in entries:
        sample = [r for r in rows if r["arm"] == arm and r["trained"] == steps]
        print(
            arm,
            steps,
            [
                (p, sum(r["success"] for r in sample if r["panel"] == p))
                for p in ("regression", "paired")
            ],
            [
                (r["goal_mm"], round(r["peak_mm"], 2), r["lock"], r["valid"])
                for r in sample
                if not r["force_N"]
            ],
        )
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("geometry", "muscle", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument(
        "--depth-grid",
        action="store_true",
        help="probe only starting and final policies, changing the COM goal alone",
    )
    run(parser.parse_args())
