"""Paired whole-body tracking PPO. All actuation is native 438-muscle excitation."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from body_variant import AC, SC
from dip_dynamics import direct
from gymnasium.spaces import Box
from squat_tracking_ppo import Trial, outcome
from squat_transfer import read
from stable_baselines3 import PPO
from torch import nn
from torch.distributions import Normal, kl_divergence

LOWER = ("pelvis",) + tuple(
    n + "_" + s for s in "rl" for n in ("femur", "tibia", "talus", "toes")
)
UPPER = ("torso", "head") + tuple(
    n + "_" + s for s in "rl" for n in ("humerus", "ulna", "lunate")
)


def rotations(m, q, ids):
    d = mj.MjData(m)
    result = []
    for row in q:
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        result.append(d.xmat[ids].reshape(-1, 3, 3))
    return np.asarray(result)


def angles(current, start, target):
    delta = current @ start.transpose(0, 2, 1)
    return np.arccos(np.clip(((delta * target).sum((1, 2)) - 1) / 2, -1, 1))


class Motion:
    """Compare segment orientation changes, not absolute donor joint positions."""

    def __init__(self, m, clip, human):
        self.ids = [m.body(n).id for n in LOWER + UPPER]
        self.shoulder = [
            m.joint(n + "_" + s).qposadr[0] for s in "rl" for n in (*SC, *AC)
        ]
        a, b = clip["qpos"], human["qpos"]
        if a.shape != b.shape or not np.array_equal(clip["dt"], human["dt"]):
            raise ValueError("unsynchronized motion")
        self.start = rotations(m, a[:1], self.ids)[0]
        self.q0 = a[0, self.shoulder]
        self.girdle = b[:, self.shoulder] - b[0, self.shoulder]
        r = np.concatenate(
            [
                rotations(m, a, self.ids[: len(LOWER)]),
                rotations(m, b, self.ids[len(LOWER) :]),
            ],
            1,
        )
        self.target = r @ r[0].transpose(0, 2, 1)

    def measure(self, d, t):
        i = min(t, len(self.target) - 1)
        err = angles(d.xmat[self.ids].reshape(-1, 3, 3), self.start, self.target[i])
        shoulder = d.qpos[self.shoulder] - self.q0 - self.girdle[i]
        return np.array(
            [
                np.sqrt(np.mean(v**2))
                for v in (err[: len(LOWER)], err[len(LOWER) :], shoulder)
            ]
        )


def imitation(errors, upper):
    # Soft error, 0 at perfect tracking. No pose overwrite or preferred technique.
    penalties = 1 - np.exp(-0.5 * (errors / np.radians([15.0, 15.0, 8.0])) ** 2)
    return -0.5 * penalties[0] - (
        0.25 * (penalties[1] + penalties[2]) if upper else 0.0
    )


class JointPolicy(nn.Module):
    def __init__(self, trial, unfreeze, seed):
        super().__init__()
        e = trial.env
        e.observation_space = Box(-np.inf, np.inf, (3124,), np.float32)
        e.action_space = Box(-1e10, 1e10, (438,), np.float32)
        self.net = PPO(
            "MlpPolicy",
            e,
            n_steps=64,
            batch_size=32,
            seed=seed,
            device="cpu",
            policy_kwargs={"log_std_init": -7.0, "net_arch": [128, 128]},
        ).policy
        nn.init.zeros_(self.net.action_net.weight)
        nn.init.zeros_(self.net.action_net.bias)
        self.teacher = trial.model.requires_grad_(False)
        for module in (self.teacher.pi.enc[-1], self.teacher.pi.dec[-1]):
            module.requires_grad_(unfreeze)

    def forward(self, rows):
        x, g, h, s, x0, g0, h0, s0, bias = rows.split(
            [2141, 277, 204, 64] * 2 + [438], 1
        )
        m = self.teacher
        prior = (bias + (m.raw(x, g, h, s) - m.raw(x0, g0, h0, s0))).clamp(0, 1)
        obs = torch.cat([m.pi.obs_norm(x), m.pi.goal_norm(g), h, s, prior], 1)
        correction = self.net.get_distribution(obs).distribution
        # The log probability is for the full, pre-clipping excitation.
        return Normal(
            prior + correction.loc, correction.scale
        ), self.net.predict_values(obs.detach()).flatten()


def row(trial, t, saved_touch=None):
    x, h, s = read(trial.env, trial.br, saved_touch=saved_touch)
    g = trial.goals[min(t, len(trial.goals) - 1)][None]
    return torch.cat([x, g, h, s], 1)


def advantages(rewards, values, tail):
    out = []
    gae = 0.0
    for r, v in zip(reversed(rewards), reversed(values), strict=True):
        gae = r + 0.99 * tail - v + 0.99 * 0.95 * gae
        tail = v
        out.append(gae)
    return out[::-1]


@torch.no_grad()
def sample(policy, trial, motion, upper, noise, budget, device, record=None):
    e = trial.env
    e.reset(seed=7)
    e.goal = trial.depth
    from squat_course_reward import Progress

    shaping = Progress()
    progressive = getattr(trial, "progressive", False)
    max_lock = 0
    min_gap = []
    normal_load = []
    k = e.session.live.knee
    k.native_newton = True
    k.acceleration_solver = direct
    e.session.live.drive.base.vectorized = True
    init = torch.cat([row(trial, 0), torch.Tensor(e.bias)[None]], 1)
    batch = []
    errors = []
    depth = []
    tail = 0.0
    clipped = 0
    poses = [e.fk.qpos.copy()]
    activations = [e.bias.copy()]
    contacts = []

    def features(index):
        state = torch.cat([row(trial, index), init], 1).to(device)
        if hasattr(policy, "condition"):
            state = policy.condition(state, index, noise is not None)
        return state

    for t in range(e.horizon):
        state = features(t)
        dist, value = policy(state)
        if t == budget:
            tail = value.item()
            break
        raw = (
            dist.mean
            if noise is None
            else dist.mean
            + dist.scale * torch.as_tensor(noise[t : t + 1], device=device)
        )
        u = raw.clamp(0, 1)
        _, r, end, cut, info = e.step(u[0].cpu().double().numpy() - e.bias)
        usable, truncated = outcome(info, cut)
        if hasattr(k, "stops") and not info["valid_transition"]:
            if noise is not None:
                raise RuntimeError(("uncertified physics", info["reason"]))
            tail = value.item()
            usable = True
            break
        if not usable:
            tail = value.item()
            break
        clipped += int((u != raw).sum())
        if info["valid_transition"]:
            errors.append(motion.measure(e.fk, t + 1))
            max_lock = max(max_lock, e.lock)
            if progressive and info["reason"] != "fall":
                r = shaping.reward(info, e.goal, e.z0 - e.com[2], e.vcom[2], e.bottom)
            if info["reason"] != "fall":
                r += imitation(errors[-1], upper)
            depth.append((e.z0 - e.com[2]) * 1000)
            if record:
                poses.append(e.fk.qpos.copy())
                activations.append(e.session.live.drive.history[-1].copy())
                contacts.append(info["support_N"])
                min_gap.append(info["rib_gap_mm"])
                normal_load.append(
                    k.stops.normal.copy()
                    if hasattr(getattr(k, "stops", None), "normal")
                    else np.zeros(2)
                )
        batch.append(
            (
                state,
                raw,
                dist.log_prob(raw).sum(1),
                dist.mean,
                dist.scale,
                value.item(),
                float(r),
            )
        )
        if end:
            break
        if truncated:
            tail = policy(features(t + 1))[1].item()
            break
    reason = info["reason"] if end or cut else "budget"
    if not batch:
        raise RuntimeError(reason)
    if not usable:
        raise RuntimeError(("uncertified transition", reason))
    x, a, lp, mu, std, v, r = zip(*batch, strict=True)
    adv = torch.tensor(advantages(r, v, tail), device=device, dtype=torch.float32)
    result = tuple(torch.cat(z) for z in (x, a, lp, mu, std)) + (
        adv,
        adv + torch.tensor(v, device=device),
    )
    report = {
        "n": len(batch),
        "valid": len(depth),
        "reason": reason,
        "peak": max([0.0] + depth),
        "lock": int(e.lock),
        "max_lock": int(max_lock),
        "standing": bool(max_lock >= 50 and not e.goal and info["reason"] != "fall"),
        "certified": bool(info["valid_transition"]),
        "return_sum": float(sum(r)),
        "rise": float(max(depth) - depth[-1]) if depth else 0.0,
        "goal_mm": round(e.goal * 1000),
        "bottom": bool(e.bottom),
        "success": bool(info["success"]),
        "clip": clipped / (438 * len(batch)),
        "steps": int(info.get("substep", e.session.live.repeat * len(batch))),
        "degrees": np.degrees(np.mean(errors, axis=0)).tolist() if errors else None,
    }
    if hasattr(k, "stops"):
        report["first_stop_ms"] = (
            1000 * k.stops.events[0][0] if k.stops.events else None
        )
        report["max_stop_work_J"] = max((r[3] for r in k.stops.events), default=0.0)
        report["max_inverse_residual"] = float(np.max(np.abs(np.asarray(k.rows)[:, 1])))
        report["stop_rows"] = len(k.stops.events)
        report["stop_work_J"] = sum(r[3] for r in k.stops.events)
    if hasattr(getattr(k, "stops", None), "contacts"):
        events = k.stops.contacts
        report["contact_steps"] = len(events)
        report["first_contact_ms"] = 1000 * events[0][0] if events else None
        report["min_gap_mm"] = float(min(e.session.clock.rib_gap.minimum))
        report["normal_work_J"] = float(sum(r[3] + r[4] for r in events))
        report["max_contact_defect"] = float(k.surface.peak)
    if record:
        np.savez(
            record,
            qpos=poses,
            act=activations,
            depth=depth,
            errors=errors,
            support=contacts,
            gap_mm=min_gap,
            normal_N=normal_load,
            names=e.session.names,
            reason=reason,
        )
    return result, report


def evaluate_rows(policy, x):
    # Keep exactly the same matrix kernels as the single-body sampler. Summing
    # 438 narrow Gaussian log densities amplifies differences between GEMM/GEMV.
    pairs = [policy(state) for state in x.split(1)]
    return Normal(
        torch.cat([p.loc for p, _ in pairs]), torch.cat([p.scale for p, _ in pairs])
    ), torch.cat([v for _, v in pairs])


def update(policy, opt, batches, *, separate=False):
    x, a, logs, mu, std, adv, returns = [
        torch.cat(v) for v in zip(*batches, strict=True)
    ]
    # Bound activation and cdist scratch memory independently of rollout length.
    width = 512 if separate else len(x)
    pieces = [slice(i, i + width) for i in range(0, len(x), width)]
    use_batch = True
    if not separate:
        with torch.no_grad():
            batched = policy(x)[0]
            use_batch = torch.equal(batched.loc, mu) and torch.equal(batched.scale, std)
            if not use_batch and getattr(policy, "batch_log_check", False):
                use_batch = bool(
                    (batched.log_prob(a).sum(1) - logs).abs().max() <= 1e-5
                )

    def evaluate(s):
        return policy(x[s]) if use_batch else evaluate_rows(policy, x[s])

    def divergence():
        total = mu.new_zeros(())
        for s in pieces:
            total += kl_divergence(Normal(mu[s], std[s]), evaluate(s)[0]).sum()
        return total.item() / len(x)

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    actor = {
        k: p
        for k, p in policy.named_parameters()
        if p.requires_grad
        and not k.startswith(
            ("value_net.", "net.value_net", "net.mlp_extractor.value_net")
        )
    }
    start = {k: p.detach().clone() for k, p in actor.items()}
    keys = ("teacher.pi.enc", "teacher.pi.dec")

    def norm(prefix, items):
        return (
            sum(
                float(z.square().sum().detach())
                for k, z in items.items()
                if k.startswith(prefix)
            )
            ** 0.5
        )

    mismatch = 0.0
    proposal = {}
    for epoch in range(2):
        opt.zero_grad()
        for s in pieces:
            dist, value = evaluate(s)
            logdiff = dist.log_prob(a[s]).sum(1) - logs[s]
            if not epoch:
                err = float(logdiff.detach().abs().max())
                if not np.isfinite(err) or err > 1e-5:
                    raise ValueError(("old log-probability mismatch", err))
                mismatch = err if s.start == 0 else max(mismatch, err)
            ratio = logdiff.exp()
            loss = (
                -torch.minimum(adv[s] * ratio, adv[s] * ratio.clamp(0.8, 1.2)).sum()
                + 0.5 * (value - returns[s]).square().sum()
            ) / len(x)
            loss.backward()
        if not epoch:
            grad = [
                norm(key, {n: p.grad for n, p in actor.items() if p.grad is not None})
                for key in keys
            ]
        if separate:
            nn.utils.clip_grad_norm_(actor.values(), 0.5, error_if_nonfinite=True)
            nn.utils.clip_grad_norm_(
                policy.value_net.parameters(), 0.5, error_if_nonfinite=True
            )
        else:
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            if separate:
                # Adam is approximately scale-invariant. A step in excitation
                # units can exceed several standard deviations on quiet muscles.
                # Express the readout proposal in relative excitation units.
                proposal["raw_kl"] = divergence()
                delta = {k: p - start[k] for k, p in actor.items()}
                delta["head.weight"] *= start["head.weight"].abs() + 1 / mu.size(1)
                groups = {
                    "trunk": [k for k in actor if k.startswith("teacher.")],
                    "readout": ["head.weight"],
                    "spread": ["log_shift"],
                }
                if {k for names in groups.values() for k in names} != set(actor):
                    raise ValueError("unknown PPO actor parameters")
                for k, p in actor.items():
                    p.copy_(start[k])
                for name, keys_in_group in groups.items():
                    for k in keys_in_group:
                        actor[k].add_(delta[k])
                    cost = divergence()
                    if not np.isfinite(cost):
                        raise ValueError("nonfinite group KL")
                    proposal[name + "_kl"] = cost
                    for k in keys_in_group:
                        actor[k].copy_(start[k])
                        delta[k] *= min(1.0, (0.008 / max(1e-15, cost)) ** 0.5)
                for k, p in actor.items():
                    p.add_(delta[k])
                break
            if divergence() > 0.02:
                break
    with torch.no_grad():
        delta = {k: p - start[k] for k, p in actor.items()}
        # Estimate a step inside the joint trust region from the full
        # proposal, then verify against actual nonlinear KL before acceptance.
        fraction = 1.0
        for i in range(24):
            if i:
                for k, p in actor.items():
                    p.copy_(start[k] + fraction * delta[k])
            kl = divergence()
            if not i:
                proposed = kl
            if 0 <= kl <= 0.02:
                break
            fraction *= (
                min(0.95, (0.018 / kl) ** 0.5) if np.isfinite(kl) and kl > 0 else 0.5
            )
        else:
            raise RuntimeError("KL backtracking failed")
        change = [
            norm(key, {n: p - start[n] for n, p in actor.items()}) for key in keys
        ]
        if any(not torch.isfinite(p).all() for p in policy.parameters()):
            raise RuntimeError("nonfinite")
    return {
        **proposal,
        "proposed": proposed,
        "kl": kl,
        "grad": grad,
        "change": change,
        "log_error": mismatch,
        "fraction": fraction,
    }


def run(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    out = args.out / args.arm
    out.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()

    def log(**record):
        record["seconds"] = time.monotonic() - tick
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(record, flush=True)

    def load(name):
        with np.load(args.bank / (name + ".npz")) as clip, np.load(args.data) as data:
            t = Trial(args.tracker, clip, ms=args.ms)
            if args.end_stops or args.contact:
                t.env.close()
                if args.contact:
                    t.env.enable_contact()
                else:
                    t.env.enable_end_stops()
            return t, Motion(t.env.m, clip, data)

    train = ["280-15", "400-30"]
    test = ["165-0", "520-15"]
    trials = {name: load(name) for name in train + test}
    dev = args.device
    p = JointPolicy(trials[train[0]][0], args.arm == "B", args.seed).to(dev)
    opt = torch.optim.Adam(
        [v for v in p.parameters() if v.requires_grad], lr=1e-5, eps=1e-5
    )

    def evaluate(n):
        for name in test:
            _, report = sample(
                p, *trials[name], True, None, 300, dev, out / f"{n}-{name}.npz"
            )
            log(eval=n, stance=name, **report)

    log(
        arm=args.arm,
        device=dev,
        end_stops=args.end_stops or args.contact,
        contact=args.contact,
        ms=args.ms,
        teacher_grad=[k for k, v in p.teacher.named_parameters() if v.requires_grad],
    )
    if args.replay:
        checkpoint = torch.load(args.replay, map_location=dev, weights_only=True)
        if checkpoint["config"]["arm"] != args.arm:
            raise ValueError("arm mismatch")
        p.load_state_dict(checkpoint["policy"])
        evaluate(int(Path(args.replay).stem))
        for t, _ in trials.values():
            t.env.close()
        return
    evaluate(0)
    total = 0
    while total < args.budget:
        samples = []
        for j, name in enumerate(train):
            left = min(125, (args.budget - total) // 2)
            if not left:
                raise ValueError("even budget required")
            trial, motion = trials[name]
            i = 0
            while left:
                noise = np.random.default_rng([args.seed, total, j, i]).standard_normal(
                    (300, 438), dtype=np.float32
                )
                batch, report = sample(
                    p, trial, motion, args.arm != "L", noise, left, dev
                )
                samples.append(batch)
                log(start=total, stance=name, **report)
                i += 1
                left -= report["n"]
        total += sum(len(s[0]) for s in samples)
        log(update=total, **update(p, opt, samples))
        if total % 2000 == 0 or total == args.budget:
            path = out / f"{total}.pt"
            torch.save(
                {
                    "policy": p.state_dict(),
                    "optimizer": opt.state_dict(),
                    "config": vars(args)
                    | {
                        "out": str(out),
                        "tracker": str(args.tracker),
                        "bank": str(args.bank),
                        "data": str(args.data),
                    },
                },
                path,
            )
            restored = JointPolicy(trials[train[1]][0], args.arm == "B", args.seed).to(
                dev
            )
            restored.load_state_dict(
                torch.load(path, map_location=dev, weights_only=True)["policy"]
            )
            with torch.no_grad():
                inp = samples[0][0][:4]
                torch.testing.assert_close(
                    p(inp)[0].mean, restored(inp)[0].mean, atol=0, rtol=0
                )
            p.load_state_dict(restored.state_dict())
            evaluate(total)
    for t, _ in trials.values():
        t.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("tracker", "bank", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", choices=["L", "A", "B"], required=True)
    parser.add_argument("--budget", type=int, default=2000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--ms", type=float, choices=(0.25, 0.5), default=0.5)
    parser.add_argument("--replay")
    parser.add_argument("--contact", action="store_true")
    parser.add_argument("--end-stops", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    run(parser.parse_args())
