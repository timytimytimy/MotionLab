"""Optim utilities shared by archived studies."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from motionlab.body.physics import mj
from motionlab.data.sensors import Sensors
from motionlab.data.web import HORIZONS
from motionlab.evaluation.validation import evaluate, score
from motionlab.experiments.studies._shared.environment import PERIOD
from motionlab.experiments.studies._shared.exploration import policy_stats
from motionlab.experiments.studies._shared.network import P, forecast_loss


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


def update(net, opt, d, web, aux, rng, targets=None):
    old_std = net.sigmas().detach()
    adv = d["adv"]
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    params = list(net.parameters())
    records = []
    for _ in range(4):
        mu, value, z = net(d["x"])
        ratio, kl, h = policy_stats(net, d, old_std, mu)
        actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        critic = F.smooth_l1_loss(value, d["ret"])
        if web is None:
            if aux:
                raise ValueError("Auxiliary losses require forecast data")
            real = intent = actor.new_zeros(())
        else:
            ix = torch.randint(len(web["train_x"]), (256,), generator=rng)
            intent = F.smooth_l1_loss(
                net.desired(web["train_x"][ix]), web["train_y"][ix], beta=0.25
            )
            real = forecast_loss(
                net.realized(z, d["raw"].clip(0, 1)), d["y"], d["mask"]
            )
        loss = actor + 0.5 * critic - 0.001 * h
        if aux:
            loss = loss + 0.2 * real + 0.1 * intent
        bc = loss.new_zeros(())
        if targets is not None:
            from motionlab.experiments.studies._shared.branches import imitation

            bc = imitation(net, targets)
            loss = loss + 0.2 * bc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        before = [p.detach().clone() for p in params]
        opt.step()
        with torch.no_grad():
            fraction = 1.0
            for _trial in range(20):
                new = net(d["x"])[0]
                ratios, kls, _ = policy_stats(net, d, old_std, new)
                if kls.mean() <= 0.04:
                    break
                # The prior accepted epoch already used part of the batch KL.
                # Search on the remaining distance, rather than rescinding
                # the trust region or making steps toward an unreachable zero.
                used = float(kl.detach().mean().clamp_min(0)) ** 0.5
                end = float(kls.mean()) ** 0.5
                scale = min(0.5, max(0.001, (0.195 - used) / max(end - used, 1e-8)))
                for p, b in zip(params, before, strict=True):
                    p.lerp_(b, 1 - scale)
                fraction *= scale
            else:
                raise RuntimeError("KL control failed")
            records.append(
                [
                    float(x)
                    for x in (
                        loss,
                        bc,
                        actor,
                        critic,
                        real,
                        intent,
                        h,
                        kls.mean(),
                        (abs(ratios - 1) > 0.2).float().mean(),
                        fraction,
                        (new - d["mu"]).square().mean().sqrt(),
                    )
                ]
            )
            if kls.mean() >= 0.036:
                break
    names = [
        "loss",
        "bc_loss",
        "actor_loss",
        "critic_loss",
        "pred_loss",
        "intent_loss",
        "entropy",
        "kl",
        "clip_fraction",
        "applied_step_fraction",
        "mu_rms",
    ]
    return dict(zip(names, np.mean(records, axis=0).tolist(), strict=True))
