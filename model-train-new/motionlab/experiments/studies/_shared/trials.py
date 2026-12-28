"""Trials utilities shared by archived studies."""

import hashlib
import json
import math
import time

import numpy as np
import torch

from motionlab.data.feedback import MotorNet, simulate
from motionlab.evaluation import motor_noise
from motionlab.evaluation.replay import cycles


def assess(
    m,
    x,
    path,
    precisions,
    levels,
    seeds,
    save=False,
    repetitions=None,
    save_noisy=False,
):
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
                reps = cfg.get("reps", 1) if repetitions is None else repetitions
                noise = motor_noise(cfg["period"] * reps, m.nu, sigma, seed)
                start = time.monotonic()
                trace = simulate(
                    m, x, policy, cfg["block"], cfg["period"], error=noise, reps=reps
                )
                seconds = time.monotonic() - start
                reports = cycles(m, trace, cfg["goal"])
                result = reports[-1]
                if (save and not sigma) or (save_noisy and sigma):
                    suffix = "" if repetitions is None else f"-x{reps}"
                    if sigma:
                        suffix += f"-s{sigma:g}-seed{seed}"
                    np.savez_compressed(path / f"{precision}{suffix}.npz", **trace)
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
                    visit_steps=cfg.get("visit_steps", 0),
                    adapt_encoder=int(cfg.get("adapt_encoder", False)),
                    adapt_transition=int(cfg.get("adapt_transition", False)),
                    teacher_hash=cfg["actions"],
                    network=digest,
                    **result,
                )
                print(
                    path.name,
                    precision,
                    sigma,
                    seed,
                    f"{sum(a['pass'] for a in reports)}/{reps}",
                    result["uninterrupted_ticks"],
                    round(result["physical_prefix_peak_mm"], 3),
                    result["first_failure"],
                    flush=True,
                )
                rows.extend({**row, **part, "requested": reps} for part in reports)
    return rows


def log_prob(action, mean, sigma):
    return (
        -0.5 * ((action - mean) / sigma) ** 2
        - math.log(sigma)
        - 0.5 * math.log(2 * math.pi)
    ).sum(-1)


def update(net, opt, obs, actions, returns, epochs=4):
    with torch.no_grad():
        old = net.policy(obs)
        prob = log_prob(actions, old, net.sigma)
        residual = returns - net.critic(obs).squeeze(-1)
        adv = (residual - residual.mean()) / residual.std(unbiased=False).clamp_min(
            0.0001
        )
    for _ in range(epochs):
        mean = net.policy(obs)
        ratio = (log_prob(actions, mean, net.sigma) - prob).clamp(-18, 18).exp()
        loss = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        mse = (net.critic(obs).squeeze(-1) - returns).square().mean()
        opt.zero_grad(set_to_none=True)
        (loss + 0.5 * mse).backward()
        torch.nn.utils.clip_grad_norm_(
            list(net.policy.parameters()) + list(net.critic.parameters()), 0.5
        )
        opt.step()
        with torch.no_grad():
            kl = 0.5 * (((net.policy(obs) - old) / net.sigma) ** 2).sum(-1).mean()
        if kl > 0.03:
            break
    with torch.no_grad():
        ratio = (
            (log_prob(actions, net.policy(obs), net.sigma) - prob).clamp(-18, 18).exp()
        )
    return {
        "kl": kl.item(),
        "clip": (abs(ratio - 1) > 0.2).float().mean().item(),
        "actor": loss.item(),
        "critic_mse": mse.item(),
        "decisions": len(obs),
    }
