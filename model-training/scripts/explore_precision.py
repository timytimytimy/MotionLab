"""Recover the last proposed Adam step from its moment estimates, without a rollout."""

import argparse
from pathlib import Path

import torch


def diagnose(path, fraction):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    p = ck["policy"]["net.log_std"]
    group = ck["optimizer"]["param_groups"][0]
    state = ck["optimizer"]["state"][group["params"][0]]
    assert (
        next(iter(ck["policy"])) == "net.log_std" and p.shape == state["exp_avg"].shape
    )
    assert group["weight_decay"] == 0 and not group["amsgrad"]
    t = int(state["step"])
    b1, b2 = group["betas"]
    m = state["exp_avg"].double() / (1 - b1**t)
    v = state["exp_avg_sq"].double() / (1 - b2**t)
    step = -group["lr"] * m / (v.sqrt() + group["eps"])
    delta = p + step.float() - p
    return {
        "step": t,
        "max_proposed": float(step.abs().max()),
        "max_scaled": float(step.abs().max() * fraction),
        "before": int(delta.count_nonzero()),
        "after": int((p + fraction * delta != p).sum()),
        "ulp": float((torch.nextafter(p, torch.zeros_like(p)) - p).abs().max()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--fraction", type=float, default=1 / 64)
    a = parser.parse_args()
    print(diagnose(a.checkpoint, a.fraction))
