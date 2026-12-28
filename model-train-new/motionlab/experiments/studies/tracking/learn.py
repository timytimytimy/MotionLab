"""Train intent, on-policy forecasts and a stochastic muscle actor with clipped PPO."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from motionlab.body.physics import model
from motionlab.data.web import HORIZONS
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.network import (
    Agent,
    P,
    forecast_loss,
    synergy,
)
from motionlab.experiments.studies._shared.optim import assess, collect


def save_log(out, **log):
    line = json.dumps(log, allow_nan=False)
    with (out / "train.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def physical(net, d, idx):
    z = net.features(d["x"][idx])
    return net.realized(z, d["raw"][idx].clip(0, 1))


@torch.no_grad()
def eval_future(net, valid, web):
    y = valid["y"]
    mask = valid["mask"]
    pred = physical(net, valid, slice(None))
    goal = net.desired(web["valid_x"])
    err = goal - web["valid_y"]
    res = {
        "val_pred_loss": float(forecast_loss(pred, y, mask)),
        "val_intent_loss": float(F.smooth_l1_loss(goal, web["valid_y"], beta=0.25)),
    }
    by_h = []
    for i, h in enumerate(HORIZONS):
        sel = mask[:, i]
        if not sel.any():
            raise ValueError(f"no complete validation windows for horizon {h}")
        target = y[sel, i, :P]
        error = pred[sel, i, :P] - target
        by_h.append(
            {
                "ms": h * 10,
                "n": int(sel.sum()),
                "com_mm": float(error[:, -3:].norm(dim=1).mean() * 50),
                "persist_mm": float(target[:, -3:].norm(dim=1).mean() * 50),
                "joint_deg": float(error[:, :-3].abs().mean() * 0.25 * 180 / np.pi),
                "persist_deg": float(target[:, :-3].abs().mean() * 0.25 * 180 / np.pi),
                "web_deg": float(err[:, i, :-3].abs().mean() * 0.25 * 180 / np.pi),
                "web_com_mm": float(err[:, i, -3:].norm(dim=1).mean() * 50),
                "support_rate": float(y[sel, i, P:].mean()),
                "touch_brier": float(
                    (pred[sel, i, P:].sigmoid() - y[sel, i, P:]).square().mean()
                ),
            }
        )
    return res | {"horizons": by_h}


def pretrain(net, d, valid, web, out, steps, seed):
    optim = torch.optim.Adam(net.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(seed)
    for j in range(steps + 1):
        if not j or j % 50 == 0 or j == steps:
            with torch.no_grad():
                pred = forecast_loss(physical(net, d, slice(None)), d["y"], d["mask"])
                intent = F.smooth_l1_loss(
                    net.desired(web["train_x"]), web["train_y"], beta=0.25
                )
                save_log(
                    out,
                    phase="warm",
                    step=j,
                    loss=float(pred + intent),
                    pred_loss=float(pred),
                    intent_loss=float(intent),
                    **eval_future(net, valid, web),
                )
        if j == steps:
            break
        idx = torch.randint(len(d["x"]), (192,), generator=rng)
        ix = torch.randint(len(web["train_x"]), (192,), generator=rng)
        intent = F.smooth_l1_loss(
            net.desired(web["train_x"][ix]), web["train_y"][ix], beta=0.25
        )
        pred = forecast_loss(physical(net, d, idx), d["y"][idx], d["mask"][idx])
        optim.zero_grad(set_to_none=True)
        (pred + intent).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()


def tensor_web(raw):
    return {
        k: torch.from_numpy(raw[k])
        for k in ["train_x", "train_y", "valid_x", "valid_y"]
    }


def start(out, seed, goal):
    if (out / "train.jsonl").exists() or (out / "initial.pt").exists():
        raise FileExistsError("new directory required for pretraining")
    torch.manual_seed(seed)
    t0 = time.monotonic()
    raw = dict(np.load(out / "web.npz", allow_pickle=False))
    m = model()
    net = Agent(synergy(m, raw["stand"]))
    torch.save(net.state_dict(), out / "initial.pt")
    assess(net, m, raw, goal, out, "baseline")
    parts = []
    for held, steps in ((False, 192), (True, 128)):
        sel = (raw["reset"][:, 0] == 140) == held
        env = Batch(m, raw | {"reset": raw["reset"][sel]}, seed + int(held))
        rng = torch.Generator().manual_seed(seed + 100 + int(held))
        d, info = collect(net, env, steps, rng)
        print("initial real", held, info, flush=True)
        parts.append({k: d[k] for k in ("x", "raw", "y", "mask")})
    torch.save(parts, out / "fresh.pt")
    pretrain(net, *parts, tensor_web(raw), out, 400, seed + 2)
    torch.save(net.state_dict(), out / "warm.pt")
    assess(net, m, raw, goal, out, "warm")
    print("pretraining seconds", time.monotonic() - t0, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--goal", type=int, default=160)
    args = p.parse_args()
    torch.set_num_threads(1)
    start(**vars(args))
