"""Direct, residual and distilled PPO on the same native 354-muscle task."""

import argparse
import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from kit_squat import cycle, mj, model, read_ref, state
from kit_student import act, evaluate, score
from torch import nn
from w0_imagine import (
    BODIES,
    TERMS,
    MotionLib,
    MuscleGeometry,
    Native,
    SkeletonKinematics,
    StepCtx,
    TrackingHeads,
    restore,
)


class Task:
    def __init__(self, folder):
        self.m = m = model()
        self.base = dict(np.load(folder / "final160/policy.npz"))
        self.period = int(self.base["period"])
        self.initial = self.base["initial"]
        path = folder / "repro160.npz"
        ref = cycle(read_ref(path, m), 55)
        np.testing.assert_allclose(ref[0], self.initial[: m.nq], atol=1e-9)
        if self.period != len(ref):
            raise ValueError("period")
        kin = SkeletonKinematics(BODIES, "cpu", m)
        mot = MotionLib([str(path)], kin, 0.01, "cpu")
        self.native = Native(m, kin, mot.ref_state(mot.clip_start))
        self.heads = TrackingHeads(kin, mot, MuscleGeometry(m, "cpu"))
        frames = (torch.arange(self.period) + mot.clip_start[0]).clamp_max(
            mot.clip_end[0]
        )
        self.goals = self.heads.goal(StepCtx(None, frames, None))
        self.goals[:, -1] = torch.arange(self.period) / self.period
        self.feet = self.native.feet
        self.d = self.reset()
        self.c0 = self.d.subtree_com[1].copy()
        self.f0 = self.d.xpos[self.feet, :2].copy()

    def reset(self, d=None):
        if d is None:
            d = mj.MjData(self.m)
        mj.mj_resetData(self.m, d)
        mj.mj_setState(
            self.m, d, np.r_[0.0, self.initial], mj.mjtState.mjSTATE_FULLPHYSICS
        )
        mj.mj_forward(self.m, d)
        return d

    def obs(self, batch, last):
        self.native.batch = batch
        ctx = StepCtx(self.native.read(), None, last)
        return torch.cat([getattr(self.heads, k)(ctx) for k in TERMS], -1)

    def data(self):
        """Fit clean actions on the actual visits of one clean and two noisy rollouts."""
        obs = []
        commands = []
        times = []
        for seed in (0, 7, 19):
            d = self.reset()
            last = torch.zeros(1, 354)
            rng = np.random.default_rng(seed)
            batch = []
            prev = []
            for i in range(3 * self.period):
                x = state(self.m, d)[1:]
                u = act(self.base, x, (i % self.period) / self.period)
                commands.append(u)
                times.append(i % self.period)
                batch.append(d)
                prev.append(last)
                if len(batch) == 48 or i == 3 * self.period - 1:
                    obs.append(self.obs(batch, torch.cat(prev)))
                    batch = []
                    prev = []
                if seed:
                    u = np.clip(u + rng.normal(0, 0.005, 354), 0, 1)
                last = torch.tensor(u, dtype=torch.float32)[None]
                d = copy.copy(d)
                d.ctrl[:] = u
                mj.mj_step(self.m, d, nstep=5)
                mj.mj_forward(self.m, d)
                if (
                    any(w.number for w in d.warning)
                    or abs(d.subtree_com[1, 0] - self.c0[0]) > 0.20
                ):
                    raise ValueError("teacher failed")
        return (
            torch.cat(obs),
            self.goals[times],
            torch.tensor(np.array(commands), dtype=torch.float32),
        )


def distill(task, pi, out, steps):
    start = time.monotonic()
    x, g, y = task.data()
    print("data", len(x), time.monotonic() - start, flush=True)
    opt = torch.optim.AdamW(pi.parameters(), lr=1e-4, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-6)
    for i in range(steps):
        idx = torch.randint(len(y), (96,))
        logits = pi.logits(x[idx], g[idx])
        err = logits.sigmoid() - y[idx]
        loss = (
            nn.functional.binary_cross_entropy_with_logits(logits, y[idx])
            + err.square().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(pi.parameters(), 2.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if (i + 1) % 50 == 0 or i == 0 or i + 1 == steps:
            print(
                "bc",
                i + 1,
                float(err.detach().square().mean().sqrt()),
                time.monotonic() - start,
                flush=True,
            )
    torch.save(pi.state_dict(), out / "distilled.pt")


# A and C act directly. B has a zero-initialised correction head, and
# retains the same trainable network size. Clipping happens after sampling.
SIGMA = 0.01


def initialize(pi, group, out):
    if group == "C":
        pi.load_state_dict(
            torch.load(out / "distilled.pt", map_location="cpu", weights_only=True)
        )
    elif group == "B":
        nn.init.zeros_(pi.dec[-1].weight)
        nn.init.zeros_(pi.dec[-1].bias)
    pi.requires_grad_(True)


@torch.no_grad()
def assess(task, pi, group, folder, tag, reps=3):
    last = torch.zeros(1, 354)

    def controller(d, x, j):
        nonlocal last
        out = pi(task.obs([d], last), task.goals[j : j + 1])[0].numpy().astype(float)
        if group == "B":
            out = act(task.base, x, j / task.period) + (out - 0.5)
        u = out.clip(0, 1)
        last = torch.tensor(u[None], dtype=torch.float32)
        return u

    trace = evaluate(task.base, m=task.m, reps=reps, controller=controller)
    report = {k: score(trace, float(k)) for k in ("160", "200")}
    np.savez_compressed(folder / f"{tag}.npz", **trace)
    (folder / f"{tag}.json").write_text(json.dumps(report, indent=2))
    print(
        "test",
        group,
        tag,
        len(trace["u"]),
        [(k, sum(x["passed"] for x in rows)) for k, rows in report.items()],
        report["200"][0]["depth_mm"],
        flush=True,
    )
    return report


def reward(h, phase):
    # Broad descent window and a standing window. No joint targets.
    x, y, z, slip = h.T
    depth = z / 200
    cost = (np.hypot(x, y) / 40) ** 2 + (slip / 40) ** 2
    rise = np.exp(-((z / 24) ** 2))
    bottom = np.exp(-(((depth - 1) / 0.22) ** 2))
    task = np.where(
        (phase >= 0.25) & (phase < 0.52), bottom, np.where(phase >= 0.76, rise, 0.0)
    )
    return 0.15 + 1.8 * task - 0.35 * np.minimum(cost, 6) - np.maximum(depth - 1.15, 0)


class Batch:
    def __init__(self, task, group, n):
        self.t = task
        self.group = group
        self.ds = [task.reset() for _ in range(n)]
        self.age = np.zeros(n, dtype=int)
        self.last = torch.zeros(n, 354)
        self.ends = 0
        self.falls = 0
        self.rejected = 0

    def features(self):
        t = self.t
        obs = t.obs(self.ds, self.last)
        idx = self.age % t.period
        goal = t.goals[idx]
        return obs, goal

    def offset(self):
        if self.group != "B":
            return 0.0
        t = self.t
        return torch.tensor(
            np.array(
                [
                    act(t.base, state(t.m, d)[1:], (i % t.period) / t.period) - 0.5
                    for d, i in zip(self.ds, self.age, strict=True)
                ]
            ),
            dtype=torch.float32,
        )

    def step(self, cmd, replace):
        t = self.t
        self.last = cmd
        stats = []
        for i, d in enumerate(self.ds):
            t0 = d.time
            d.ctrl[:] = cmd[i].numpy()
            mj.mj_step(t.m, d, nstep=5)
            mj.mj_forward(t.m, d)
            if any(w.number for w in d.warning) or abs(d.time - t0 - 0.01) > 1e-8:
                # No auto-reset transition may be used as a PPO sample.
                print(
                    "discard",
                    i,
                    self.age[i],
                    t0,
                    [w.number for w in d.warning],
                    flush=True,
                )
                self.rejected += 1
                self.ends += 1
                self.age[i] = 0
                t.reset(d)
                self.last[i].zero_()
                self.last[i] = replace(i)
                d.ctrl[:] = self.last[i].numpy()
                mj.mj_step(t.m, d, nstep=5)
                mj.mj_forward(t.m, d)
                if any(w.number for w in d.warning) or abs(d.time - 0.01) > 1e-8:
                    raise RuntimeError("invalid restart")
            shift = (t.c0 - d.subtree_com[1]) * 1000
            slip = 1000 * np.linalg.norm(d.xpos[t.feet, :2] - t.f0, axis=1).max()
            stats.append([*shift, slip, d.body("head").xpos[2]])
        h = np.array(stats)
        if not np.isfinite(h).all():
            raise ValueError("simulation")
        self.age += 1
        fail = (abs(h[:, :2]).max(1) > 200) | (h[:, 4] < 0.7)
        done = fail | (self.age >= 3 * t.period)
        r = reward(h[:, :4], ((self.age - 1) % t.period) / t.period) - 8 * fail
        self.ends += int(done.sum())
        self.falls += int(fail.sum())
        for i in np.flatnonzero(done):
            t.reset(self.ds[i])
            self.last[i].zero_()
            self.age[i] = 0
        return torch.tensor(r, dtype=torch.float32), torch.tensor(done)


def value_inputs(pi, x, g):
    return torch.cat([pi.obs_norm(x), pi.goal_norm(g)], -1).clamp(-6, 6)


def returns(r, done, v, last, gamma=0.99, lam=0.97):
    adv = torch.empty_like(r)
    gae = 0.0
    for j in reversed(range(len(r))):
        alive = (~done[j]).float()
        gae = r[j] - v[j] + gamma * alive * (last + lam * gae)
        adv[j] = gae
        last = v[j]
    return adv, adv + v


@torch.no_grad()
def collect(env, pi, value, horizon, rng):
    records = []
    for _ in range(horizon):
        x, g = env.features()
        mu = pi(x, g)
        eps = torch.randn(mu.shape, generator=rng)
        # Store noise before clipping and before adding the fixed offset.
        cmd = (mu + env.offset() + SIGMA * eps).clamp(0, 1)
        v = value(value_inputs(pi, x, g)).squeeze(-1)

        def replace(i, x=x, g=g, mu=mu, v=v, eps=eps):
            # Terminate the preceding fragment and sample a fresh action at reset.
            if records:
                records[-1][5][i] = True
            x[i] = env.t.obs([env.ds[i]], torch.zeros(1, 354))[0]
            g[i] = env.t.goals[0]
            mu[i] = pi(x[i : i + 1], g[i : i + 1])[0]
            v[i] = value(value_inputs(pi, x[i : i + 1], g[i : i + 1])).squeeze()
            eps[i] = torch.randn(354, generator=rng)
            offset = env.offset()[i] if env.group == "B" else 0.0
            return (mu[i] + offset + SIGMA * eps[i]).clamp(0, 1)

        r, done = env.step(cmd, replace)
        records.append((x, g, mu, eps, r, done, v))
    last = value(value_inputs(pi, *env.features())).squeeze(-1)
    x, g, mu, eps, r, done, v = [torch.stack(a) for a in zip(*records, strict=True)]
    adv, target = returns(r, done, v, last)
    return [a.flatten(0, 1) for a in (x, g, mu, eps, adv, target)], float(r.mean())


def ratio_and_kl(mean, old, noise):
    delta = (mean - old) / SIGMA
    kl = delta.square().sum(-1) * 0.5
    return ((noise * delta).sum(-1) - kl).clamp(-40, 40).exp(), kl


def update(pi, value, opt, vo, data, epochs=3):
    x, g, old, eps, adv, target = data
    vinputs = value_inputs(pi, x, g)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    params = list(pi.parameters())
    stats = []
    for _ in range(epochs):
        loss = nn.functional.smooth_l1_loss(value(vinputs).squeeze(-1), target)
        vo.zero_grad(set_to_none=True)
        loss.backward()
        vo.step()
        ratio, _ = ratio_and_kl(pi(x, g), old, eps)
        objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
        opt.zero_grad(set_to_none=True)
        (-objective).backward()
        nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        with torch.no_grad():
            before = [p.clone() for p in params]
            opt.step()
            # Limit the joint KL across all 354 channels, including on B.
            scale = 1.0
            for _trial in range(6):
                new = pi(x, g)
                ratios, kl = ratio_and_kl(new, old, eps)
                if kl.mean() <= 0.04:
                    break
                f = min(0.7, (0.018 / float(kl.mean())) ** 0.5)
                scale *= f
                for p, b in zip(params, before, strict=True):
                    p.lerp_(b, 1 - f)
            else:
                for p, b in zip(params, before, strict=True):
                    p.copy_(b)
                break
            stats.append(
                (
                    float(kl.mean()),
                    float(((ratios - 1).abs() > 0.2).float().mean()),
                    scale,
                )
            )
            opt.param_groups[0]["lr"] *= min(
                1.6, max(0.2, (0.012 / max(1e-9, float(kl.mean()))) ** 0.5)
            )
    return stats


def run(task, pi, args):
    group = args.group
    root = args.out / f"{group}-{args.seed}"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({**vars(args), "sigma": SIGMA}, indent=2, default=str)
    )
    initialize(pi, group, args.out)
    torch.manual_seed(args.seed)
    value = nn.Sequential(nn.Linear(2418, 128), nn.Tanh(), nn.Linear(128, 1))
    opt = torch.optim.Adam(pi.parameters(), lr=1e-6)
    vo = torch.optim.Adam(value.parameters(), lr=0.001)
    rng = torch.Generator().manual_seed(args.seed)
    env = Batch(task, group, args.envs)
    assess(task, pi, group, root, "start")
    start = time.monotonic()
    for i in range(args.rounds):
        data, r = collect(env, pi, value, args.horizon, rng)
        stats = update(pi, value, opt, vo, data)
        record = {
            "steps": (i + 1) * args.envs * args.horizon,
            "seconds": time.monotonic() - start,
            "mean_reward": r,
            "falls": env.falls,
            "rejected": env.rejected,
            "epochs": len(stats),
            "lr": opt.param_groups[0]["lr"],
            "stats": stats,
        }
        with (root / "learn.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            group,
            record["steps"],
            round(record["seconds"], 2),
            round(r, 4),
            env.falls,
            len(stats),
            record["lr"],
            flush=True,
        )
        if i + 1 in (args.rounds, args.rounds // 2, 8):
            torch.save(
                {
                    "pi": pi.state_dict(),
                    "value": value.state_dict(),
                    "group": group,
                    "steps": record["steps"],
                    "seed": args.seed,
                },
                root / f"weights-{record['steps']}.pt",
            )
    pi.load_state_dict(
        torch.load(root / f"weights-{record['steps']}.pt", weights_only=True)["pi"]
    )
    assess(task, pi, group, root, "end")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("group", choices=["A", "B", "C", "distill"])
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--bc", type=int, default=300)
    cli.add_argument("--envs", type=int, default=16)
    cli.add_argument("--horizon", type=int, default=64)
    cli.add_argument("--rounds", type=int, default=8)
    args = cli.parse_args()
    if (
        min(args.envs, args.horizon, args.rounds, args.bc) < 1
        or args.horizon * args.envs < 2
    ):
        cli.error("positive budget required with batch size >=2")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.out.mkdir(exist_ok=True)
    task = Task(args.folder)
    pi = restore(os.environ["W0_WEIGHTS"])[1]
    if args.group == "distill":
        if (args.out / "distilled.pt").exists():
            raise FileExistsError("Use a new experiment folder")
        distill(task, pi, args.out, args.bc)
    else:
        run(task, pi, args)


if __name__ == "__main__":
    main()
