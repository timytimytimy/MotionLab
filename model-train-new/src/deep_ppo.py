"""PPO on state feedback of a validated 354-muscle policy.

The stochastic action changes the size of a learned response along one or all
muscle directions. The 354 outputs and physical state are still recomputed by
the same closed-loop network. PPO probabilities refer to the *sampled latent*,
before deterministic decoding and physical excitation limits.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from command_ppo import clearance, value
from deep_audit import check, write_csv
from deep_evaluate import motor_noise
from deep_feedback import MotorNet, ResponsiveMotor, simulate
from demonstrations import rollout, stand_state
from physics import independent, mj, model
from skill_policy import summary


def head(width, out):
    return nn.Sequential(nn.Linear(width, 96), nn.Tanh(), nn.Linear(96, out))


class CorrectionPolicy(nn.Module):
    """Frozen learned decoder, trainable stochastic actor and value estimate."""

    def __init__(self, body, nominal, modes, interval, sigma):
        super().__init__()
        if interval < 1 or sigma <= 0 or modes not in (1, 31):
            raise ValueError("Invalid latent policy dimensions")
        self.body = body.float().eval().requires_grad_(False)
        self.register_buffer("nominal", nominal.float())
        dim = len(body.center) + len(body.base) + 31
        self.policy = head(dim, modes)
        self.critic = head(dim, 1)
        for net in [self.policy, self.critic]:
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
        self.modes = modes
        self.interval = interval
        self.sigma = sigma

    @classmethod
    @torch.no_grad()
    def warm_start(cls, weights, branches, modes, interval, sigma):
        body, meta = MotorNet.load(weights)
        cfg = json.loads((branches / "config.json").read_text())
        if (
            not isinstance(body, ResponsiveMotor)
            or body.lagged
            or meta.get("reps", 1) != 1
        ):
            raise ValueError("Expected one verified response policy")
        if (
            cfg["actions"] != meta["actions"]
            or cfg["block"] != meta["block"]
            or cfg["initial"] != meta["initial"]
        ):
            raise ValueError("Wrong source for the learned readout")
        with np.load(branches / "impulses.npz", allow_pickle=False) as f:
            obs = torch.from_numpy(f["obs"])
            u = torch.from_numpy(f["action"])
        z = (obs[..., body.indices] - body.center) / body.scale
        h = body.hidden(z)
        nominal = torch.linalg.pinv(h) @ u
        if (h @ nominal - u).abs().max() > 1.0e-7:
            raise ValueError("Cannot separate the learned nominal response")
        return cls(body, nominal, modes, interval, sigma), {
            k: v for k, v in meta.items() if k != "model"
        }

    @torch.no_grad()
    def encode(self, x, memory=None):
        body = self.body
        z = (x[..., body.indices].float() - body.center) / body.scale
        h = body.hidden(z, memory)
        current = body.readout(z, h)
        axes = (h @ body.axes).view(*h.shape[:-1], current.shape[-1], -1)
        component = (axes * (current - h @ self.nominal)[..., None]).sum(-2)
        signals = torch.cat((z.tanh(), h, (component * 100).tanh()), -1)
        return signals, current, axes, component

    def sensor_stream(self):
        """Share the same causal observation update in sampling and deployment."""
        memory = None

        def encode(x):
            nonlocal memory
            bundle = self.encode(x, memory)
            if self.body.forecast is not None:
                offset = len(self.body.center)
                memory = bundle[0][..., offset : offset + len(self.body.base)]
            return bundle

        return encode

    @staticmethod
    def decode(bundle, action):
        _, current, axes, component = bundle
        return (current + (axes * (component * action)[..., None, :]).sum(-1)).clamp(
            0.0, 1.0
        )

    def deterministic(self):
        # A fixed decision interval, not a phase or a time signal to the model.
        held = None
        left = 0
        encode = self.sensor_stream()

        def forward(x):
            nonlocal held, left
            signals = encode(x)
            if left == 0:
                held = self.policy(signals[0])
                left = self.interval
            left -= 1
            return self.decode(signals, held)

        return forward

    def save(self, path, meta):
        torch.save(
            {
                "architecture": "excitation-ppo-v1",
                "meta": meta,
                "modes": self.modes,
                "interval": self.interval,
                "sigma": self.sigma,
                "state": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path):
        ckpt = torch.load(path, weights_only=True, map_location="cpu")
        if (
            ckpt["architecture"] != "excitation-ppo-v1"
            or ckpt["meta"]["mujoco"] != mj.__version__
        ):
            raise ValueError("Wrong architecture or physics version")
        weights = ckpt["state"]
        body = ResponsiveMotor(
            **{
                k.removeprefix("body."): v
                for k, v in weights.items()
                if k.startswith("body.")
            }
        )
        net = cls(
            body, weights["nominal"], ckpt["modes"], ckpt["interval"], ckpt["sigma"]
        )
        net.load_state_dict(weights)
        return net, ckpt["meta"]


def log_prob(action, mean, sigma):
    return (
        -0.5 * ((action - mean) / sigma) ** 2
        - math.log(sigma)
        - 0.5 * math.log(2 * math.pi)
    ).sum(-1)


def terminal_credit(m, run, goal, period):
    """Use the previous command reward and mask actions after the first violation."""
    s = summary(run, goal, period=period)
    ids = independent(m)
    lo, hi = m.jnt_range[ids].T
    q = run["states"][1:, :, m.jnt_qposadr[ids]]
    k = np.arange(period)[:, None]
    bad = np.any((q < lo) | (q > hi), axis=-1)
    joint_steps = (~np.maximum.accumulate(bad, axis=0)).sum(0)
    s["valid"] = np.minimum(s["valid"], joint_steps)
    s["depth"] = np.where(k < s["valid"], run["metrics"][:, :, 2], 0.0).max(0)
    s["hit"] &= s["valid"] == period
    score = value(s, goal, clearance(m, run), period=period)
    return s, score


@torch.no_grad()
def sample(m, x, net, cfg, rng, agent_rng, pairs, threads, low, high, explore=True):
    period, block = cfg["period"], cfg["block"]
    levels = np.linspace(low, high, pairs)
    impulses = rng.standard_normal((period, pairs, m.nu)) * levels[None, :, None]
    noise = np.concatenate((impulses, impulses), axis=1)
    observations = []
    choices = []
    times = []
    action = None
    control = None
    encode = net.sensor_stream()

    def act(state, load, t):
        nonlocal action, control
        if t % block == 0:
            signals = encode(torch.from_numpy(state))
            if (t // block) % net.interval == 0:
                z = signals[0]
                mean = net.policy(z)
                eps = torch.randn(pairs, net.modes, generator=agent_rng)
                action = (
                    mean + net.sigma * torch.cat((eps, -eps), 0) if explore else mean
                )
                observations.append(z)
                choices.append(action)
                times.append(t)
            control = net.decode(signals, action).double().numpy()
        return control

    r = rollout(m, x, act, noise, threads, training_prefix=True)
    metrics, scores = terminal_credit(m, r, cfg["goal"], period)
    starts = np.asarray(times)[:, None]
    # The decision that caused failure receives its penalty, no padded decision does.
    mask = torch.from_numpy(starts <= np.minimum(metrics["valid"], period - 1))
    obs = torch.stack(observations)[mask]
    taken = torch.stack(choices)[mask]
    ret = torch.from_numpy(scores).float().expand(len(times), -1)[mask] / 50.0
    return obs, taken, ret, metrics, scores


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


def verify_initial(m, x, net, cfg):
    old = simulate(m, x, net.body, cfg["block"], cfg["period"])
    now = simulate(m, x, net.deterministic(), cfg["block"], cfg["period"])
    if (
        not check(m, old, cfg["goal"])["pass"]
        or not np.array_equal(old["u"], now["u"])
        or not np.array_equal(old["states"], now["states"])
    ):
        raise ValueError("The zero update must preserve the full closed-loop movement")
    return check(m, now, cfg["goal"])["physical_prefix_peak_mm"]


def train(
    m,
    x,
    web,
    weights,
    branches,
    out,
    seed=7,
    pairs=8,
    updates=16,
    threads=6,
    scalar=False,
    episode=False,
    sigma=0.1,
    low=0.00125,
    high=0.00175,
    hold=4,
    lr=0.0001,
):
    if min(pairs, updates, threads, hold) < 1 or not 0 <= low <= high <= 1:
        raise ValueError("Invalid physical training budget or noise range")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed + 97)
    net, meta = CorrectionPolicy.warm_start(
        weights, branches, 1 if scalar else 31, hold, sigma
    )
    if hashlib.sha256(x.tobytes()).hexdigest() != meta["initial"]:
        raise ValueError("Start state mismatch")
    if episode:
        net.interval = math.ceil(meta["period"] / meta["block"])
    initial = verify_initial(m, x, net, meta)
    out.mkdir(parents=True, exist_ok=False)
    cfg = {
        "seed": seed,
        "pairs": pairs,
        "updates": updates,
        "threads": threads,
        "scalar": scalar,
        "episode": episode,
        "sigma": sigma,
        "low": low,
        "high": high,
        "interval": net.interval,
        "lr": lr,
        "mujoco": mj.__version__,
        "initial_peak_mm": initial,
        "weights": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "web": hashlib.sha256(web.read_bytes()).hexdigest(),
        "goal": meta["goal"],
        "period": meta["period"],
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    opt = torch.optim.Adam(
        [
            {"params": net.policy.parameters(), "lr": lr},
            {"params": net.critic.parameters(), "lr": 0.0005},
        ],
        eps=1.0e-5,
    )
    print("zero update", initial, cfg, flush=True)
    start = time.monotonic()
    with (out / "learning.jsonl").open("w") as log:
        for i in range(updates):
            obs, taken, ret, s, reward = sample(
                m, x, net, meta, rng, generator, pairs, threads, low, high
            )
            report = update(net, opt, obs, taken, ret)
            row = {
                "update": i + 1,
                "steps": (i + 1) * pairs * 2 * meta["period"],
                "returns": float(reward.mean()),
                "successes": int(s["hit"].sum()),
                "episodes": 2 * pairs,
                "valid": int(s["valid"].sum()),
                "seconds": time.monotonic() - start,
                **report,
            }
            if not all(np.isfinite(x) for x in row.values()):
                raise FloatingPointError("Non-finite update")
            print(json.dumps(row), file=log, flush=True)
            if i == 0 or (i + 1) % 4 == 0 or i == updates - 1:
                print(
                    i + 1,
                    row["steps"],
                    row["successes"],
                    row["valid"],
                    round(row["returns"], 2),
                    round(row["kl"], 5),
                    round(row["seconds"], 1),
                    flush=True,
                )
            if i + 1 in {updates // 2, updates}:
                net.save(out / ("policy.pt" if i + 1 == updates else "half.pt"), meta)


@torch.no_grad()
def evaluate_models(m, x, models, out, levels, seeds, save, baseline):
    reports = []
    for p in models:
        net, cfg = CorrectionPolicy.load(p)
        net.eval()
        if cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest():
            raise ValueError("Start state mismatch")
        for s in levels:
            for seed in seeds if s else [0]:
                e = motor_noise(cfg["period"], m.nu, s, seed)
                fn = net.body if baseline else net.deterministic()
                r = simulate(m, x, fn, cfg["block"], cfg["period"], error=e)
                audit = check(m, r, cfg["goal"])
                reports.append(
                    {
                        "group": p.parent.name,
                        "weights": p.stem,
                        "baseline": int(baseline),
                        "motor_noise": s,
                        "noise_seed": seed,
                        "modes": net.modes,
                        "interval": net.interval,
                        **audit,
                    }
                )
                if save:
                    movie = p.parent / ("baseline" if baseline else p.stem)
                    movie.mkdir(exist_ok=True)
                    np.savez_compressed(movie / f"{seed}-{s:g}.npz", **r)
            group = [
                row
                for row in reports
                if row["group"] == p.parent.name
                and row["weights"] == p.stem
                and row["motor_noise"] == s
            ]
            print(
                p.parent.name,
                p.stem,
                s,
                sum(a["pass"] for a in group),
                len(group),
                round(np.mean([a["uninterrupted_ticks"] for a in group]), 1),
                flush=True,
            )
        write_csv(out, reports)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    tasks = parser.add_subparsers(dest="task", required=True)
    t = tasks.add_parser("train")
    for name in ("weights", "branches", "out"):
        t.add_argument(name, type=Path)
    for name, default in [
        ("seed", 7),
        ("pairs", 8),
        ("updates", 16),
        ("threads", 6),
        ("hold", 4),
        ("lr", 0.0001),
        ("low", 0.00125),
        ("high", 0.00175),
        ("sigma", 0.1),
    ]:
        t.add_argument("--" + name, type=type(default), default=default)
    t.add_argument("--scalar", action="store_true")
    t.add_argument("--episode", action="store_true")
    e = tasks.add_parser("verify")
    e.add_argument("out", type=Path)
    e.add_argument("models", type=Path, nargs="+")
    e.add_argument(
        "--levels", type=float, nargs="+", default=[0.0, 0.001, 0.00125, 0.0015]
    )
    e.add_argument("--seeds", type=int, nargs="+", default=[88, 1703, 5009])
    e.add_argument("--save", action="store_true")
    e.add_argument("--baseline", action="store_true")
    args = vars(parser.parse_args())
    m = model()
    with np.load(args["web"], allow_pickle=False) as f:
        x = stand_state(m, f)
    if args.pop("task") == "train":
        train(m, x, **args)
    else:
        args.pop("web")
        evaluate_models(m, x, **args)
