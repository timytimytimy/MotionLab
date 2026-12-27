"""Train intent, on-policy forecasts and a stochastic muscle actor with clipped PPO."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import HORIZONS
from environment import PERIOD, Batch, Sensors
from network import Agent, P, forecast_loss, synergy
from physics import mj, model
from validation import evaluate, score


def save_log(out, **log):
    line = json.dumps(log, allow_nan=False)
    with (out / "train.jsonl").open("a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def labels(start, after, contact, done):
    """One target per horizon. Include the terminal transition, never its reset."""
    length, batch = start.shape[:2]
    y = torch.zeros(length, batch, len(HORIZONS), P + 2)
    valid = torch.zeros(length, batch, len(HORIZONS), dtype=torch.bool)
    ends = done.long().cumsum(dim=0) - done.long()
    for i, h in enumerate(HORIZONS):
        n = length - h + 1
        if n <= 0:
            continue
        y[:n, :, i, :P] = after[h - 1 :] - start[:n]
        y[:n, :, i, P:] = contact[h - 1 :]
        valid[:n, :, i] = ends[h - 1 :] == ends[:n]
    y[~valid] = 0
    return y.flatten(0, 1), valid.flatten(0, 1)


@torch.no_grad()
def collect(agent, env, steps, rng, exploration=None, fork=None):
    prev = None
    rhos, frames = [], []
    batch = []
    terms = {}
    fails = success = 0
    for t in range(steps):
        if fork is not None and t == 48 and np.isfinite(fork.distance):
            # Reserve 320 control steps for nine trials and one post-update replay.
            terms = {k: v * steps / t for k, v in terms.items()}
            break
        x = env.obs()
        if fork is not None and t < 48:
            fork.offer(env, x)
        mu, v, _ = agent(x)
        if exploration is None:
            raw = agent.sample(mu, rng)
        else:
            raw, rho, frame = exploration.sample(agent, env, mu, rng, prev)
            prev = raw - mu
            if hasattr(exploration, "current"):
                prev = prev - exploration.current
            rhos.append(rho)
            if frame is not None:
                frames.append(frame)
        u = raw.clip(0, 1)
        start = env.sense.outcome(env.current)
        scores, done, after, contact, fail, ok = env.step(u.numpy())
        for k, t in scores.items():
            terms[k] = terms.get(k, 0.0) + float(t.mean()) / steps
        r = sum(scores.values())
        fails += int(fail.sum())
        success += int(ok.sum())
        batch.append(
            (
                x,
                mu,
                raw,
                v,
                torch.as_tensor(r, dtype=torch.float32),
                torch.from_numpy(done),
                torch.from_numpy(start),
                torch.from_numpy(after),
                torch.from_numpy(contact),
            )
        )
    x, mu, raw, v, r, done, start, after, contact = [
        torch.stack(a) for a in zip(*batch, strict=True)
    ]
    y, mask = labels(start, after, contact, done)
    last = agent(env.obs())[1]
    adv = advantages(r, v, done, last)
    rows = [x, mu, raw, adv, adv + v]
    data = {
        k: t.flatten(0, 1)
        for k, t in zip(["x", "mu", "raw", "adv", "ret"], rows, strict=True)
    }
    data.update(y=y, mask=mask)
    if rhos:
        data.update(rho=torch.cat(rhos), width=len(env.ds))
    if frames:
        data["frames"] = torch.cat(frames)
    diagnostics = {}
    if hasattr(exploration, "finish"):
        exploration.finish(data)
        executed = raw.clip(0, 1) - mu.clip(0, 1)
        diagnostics = {
            "exploration_rms": float(executed.square().mean().sqrt()),
            "exploration_bias": float(executed.mean()),
            "innovation_scale": float(data["innovation_scale"].mean()),
        }
    if "pulse" in data:
        diagnostics["pulse_steps"] = int(data["pulse"].abs().any(1).sum())
    return data, {
        **diagnostics,
        "reward": float(r.mean()),
        "terms": terms,
        "failures": fails,
        "partial_success": success,
        "valid": mask.sum(0).tolist(),
        "ends": int(done.sum()),
    }


def advantages(r, v, done, last, gamma=0.99, lam=0.96):
    out = torch.empty_like(r)
    running = 0.0
    for j in reversed(range(len(r))):
        running = r[j] - v[j] + gamma * (~done[j]) * (last + lam * running)
        out[j] = running
        last = v[j]
    return out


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


@torch.no_grad()
def assess(net, m, web, goal, out, tag):
    spec = {
        "initial": np.r_[web["stand"], np.zeros(m.nv), web["activation"]],
        "period": PERIOD,
    }
    sense = Sensors(m, web["stand"])
    peak = rise = 0.0
    hold = 0

    ground = getattr(net, "ground_feedback", False)
    previous_contact = None

    def update_load(load):
        nonlocal previous_contact
        previous_contact = load[None, :]

    def act(d, x, i):
        nonlocal peak, rise, hold
        if d.time == 0:
            d.ctrl[:] = d.act
            # Set the initial previous excitation before the first decision only.
            mj.mj_forward(m, d)
            if ground:
                update_load(sense.initial_contact(d))
        s = sense.read([d])
        depth = s["depth"][0]
        peak = max(peak, depth)
        rise = max(rise, min(peak / goal, 1) - max(depth, 0) / goal)
        # An event starts the next task. Do not restart the physics, reset foot
        # coordinates, or tell the actor where it is on an evaluator clock.
        stable = (
            abs(depth) <= 10
            and abs(s["v"][0, 2]) < 60
            and abs(s["knee"][0]).max() < 5
            and rise > 0
            and abs(s["xy"][0]).max() < 30
            and np.linalg.norm(s["foot"][0], axis=1).max() < 30
            and s["support"][0].min() > 0
        )
        hold = hold + 1 if stable else 0
        if peak >= goal and rise >= 0.9 and hold >= 50:
            peak = rise = 0.0
            hold = 0
        obs = sense.obs(
            s,
            np.array([goal]),
            np.array([peak]),
            np.array([rise]),
            contact=previous_contact,
        )
        return net(obs)[0][0].clip(0, 1).numpy().astype(float)

    run = evaluate(spec, act, m=m, observe_contact=update_load if ground else None)
    np.savez_compressed(out / f"{tag}.npz", **run)
    rows = score(run, goal)
    h = run["metrics"]
    w = run["loads"]
    bad = (
        (np.max(abs(h[:, :2]), axis=1) >= 30)
        | (h[:, 3] >= 30)
        | (w[:, :, :2].min((1, 2)) <= 0)
        | (w[:, :, 2].max(1) >= 1)
    )
    count = int(np.argmax(bad)) if bad.any() else len(bad)
    result = {
        "goal": goal,
        "steps": len(h),
        "prefix": count,
        "valid_depth": float(h[:count, 2].max(initial=0)),
        "reached": sum(row["passed"] for row in rows),
        "rows": rows,
    }
    (out / f"{tag}.json").write_text(json.dumps(result, indent=2))
    print(tag, {k: v for k, v in result.items() if k != "rows"}, flush=True)
    return result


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
