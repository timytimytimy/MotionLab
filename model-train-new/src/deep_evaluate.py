"""Independent from-standing tests for a frozen, learned excitation network.

No demonstrations, action traces, reference or search code are invoked in the
policy. A noise test changes the delivered stimulation, never the body state.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from deep_audit import check, write_csv
from deep_feedback import MotorNet, simulate
from demonstrations import stand_state
from physics import model


def motor_noise(frames, channels, level, seed):
    if not np.isfinite(level) or level < 0:
        raise ValueError("Invalid motor noise")
    if level == 0:
        return None
    return np.random.default_rng(seed).standard_normal((frames, channels)) * level


def assess(m, x, path, precisions, levels, seeds, save=False):
    file = path / "policy.pt"
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    rows = []
    for precision in precisions:
        # Reload for each dtype. Casting back from float32 would destroy the control.
        policy, cfg = MotorNet.load(file)
        if "history" not in cfg:
            # Early checkpoints stored the training metadata beside the model.
            original = json.loads((path.parent / "config.json").read_text())
            if any(
                cfg[k] != original[k]
                for k in ("mujoco", "block", "period", "seed", "goal")
            ):
                raise ValueError("Mismatched training manifest")
            cfg = {**original, **cfg}
        if cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest():
            raise ValueError("Network trained on another initial state")
        policy.eval().requires_grad_(False).to(dtype=getattr(torch, precision))
        for sigma in levels:
            for seed in seeds if sigma else [0]:
                noise = motor_noise(cfg["period"], m.nu, sigma, seed)
                start = time.monotonic()
                trace = simulate(m, x, policy, cfg["block"], cfg["period"], error=noise)
                seconds = time.monotonic() - start
                result = check(m, trace, cfg["goal"])
                if save and not sigma:
                    np.savez_compressed(path / f"{precision}.npz", **trace)
                row = dict(
                    group=path.parent.name,
                    policy=path.name,
                    mode=cfg["mode"],
                    training_seed=cfg["seed"],
                    precision=precision,
                    motor_noise=sigma,
                    noise_seed=seed,
                    seconds=seconds,
                    block=cfg["block"],
                    history=cfg["history"],
                    width=cfg["width"],
                    joint_code=int(cfg.get("joint_code", False)),
                    locality=int(cfg.get("locality", False)),
                    interior=int(cfg.get("interior", False)),
                    measurement_steps=cfg["steps"],
                    teacher_hash=cfg["actions"],
                    network=digest,
                    **result,
                )
                print(
                    path.name,
                    precision,
                    sigma,
                    seed,
                    result["pass"],
                    result["uninterrupted_ticks"],
                    round(result["physical_prefix_peak_mm"], 3),
                    result["first_failure"],
                    flush=True,
                )
                rows.append(row)
    return rows


def main():
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("web", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument(
        "--precisions",
        nargs="+",
        choices=["float64", "float32"],
        default=["float64", "float32"],
    )
    p.add_argument("--levels", nargs="+", type=float, default=[0])
    p.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 42, 73, 101])
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    m = model()
    with np.load(args.web, allow_pickle=False) as data:
        x = stand_state(m, data)
    rows = []
    for path in args.paths:
        rows.extend(
            assess(m, x, path, args.precisions, args.levels, args.seeds, args.save)
        )
    write_csv(args.output, rows)


if __name__ == "__main__":
    main()
