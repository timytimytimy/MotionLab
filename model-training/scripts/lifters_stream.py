"""Continuous, on-policy lifters experiment. No state updates between repetitions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lifters_direct import Direct
from lifters_env import Worlds
from lifters_inference import GraphInference
from squat_bank import configure
from torch.distributions import Normal, kl_divergence
from web_ppo import EndToEnd, fingerprint, load, model_id, setup


def reward(report, history, goal, timeout):
    """Online equivalent of web_ppo.objective + stability."""
    depth, vel, support, gap, asym, lock, slip, fall, passed, valid = report.unbind(1)
    frac = (depth / goal).clamp(0, 1)
    slow = (-vel.square()).exp() * support
    reach = torch.maximum(history[:, 0], frac * slow)
    features = torch.stack(
        [
            reach,
            frac * (-(vel / 0.2).square()).exp() * support,
            reach * (1 - frac) * slow,
            (-gap / goal).clamp(0, 1) * support,
            lock / 50,
            (slip / 30).tanh(),
        ],
        1,
    )
    best = history.maximum(features)
    out = (best - history) @ report.new_tensor([1.0, 1.0, 2.0, 1.0, 2.0, -1.0])
    out -= ((1 - support) + frac * asym.tanh()) / 300
    out += 8 * passed - 5 * fall - 2 * timeout.double()
    best.masked_fill_(
        (passed.bool() | fall.bool() | timeout | ~valid.bool())[:, None], 0
    )
    return torch.where(valid.bool(), out, 0.0), best


def gae(rewards, values, terminal, valid, lam=0.95):
    # gamma=1 as in the finite-horizon task. A rejected transition is
    # masked; its predecessor bootstraps from its own valid next state.
    adv = torch.zeros_like(rewards)
    tail = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        estimate = (
            rewards[t]
            - values[t]
            + torch.where(terminal[t], 0.0, values[t + 1] + lam * tail)
        )
        tail = torch.where(valid[t], estimate, 0.0)
        adv[t] = tail
    return adv, adv + values[:-1]


class Stream:
    def __init__(self, w, reps, policy=None):
        self.w = w
        w.reset()
        self.reps = reps
        self.age = torch.zeros_like(w.lock)
        self.hist = w.b.q.new_zeros(w.b.n, 6)
        self.x = w.observe()
        self.infer = GraphInference(policy, self.x) if policy is not None else None

    @torch.no_grad()
    def collect(self, p, length, noise, progress=None):
        w = self.w
        results = []
        retry = getattr(w.b, "retry_count", 0)
        latency = []
        violations = []
        for z in noise:
            tick = time.monotonic()
            x = self.x
            if self.infer is not None:
                d, v = self.infer.distribution(p, x)
            else:
                d, v = p(x)
            a = d.mean + d.scale * z
            report = w.step(a, self.reps)

            violations.append((~(w.b.errors < w.limits)).sum(0))
            self.age += 1
            valid = report[:, -1].bool()
            timeout = (self.age >= 300 * self.reps) & ~w.done
            done = w.done | timeout
            r, self.hist = reward(report, self.hist, w.goal * 1000, timeout)
            results.append(
                (x, a, d.log_prob(a).sum(1), d.mean, d.scale, v, r, done, valid, report)
            )
            w.reset_lanes(done)
            self.age.masked_fill_(done, 0)
            self.x = w.observe()
            if self.x.is_cuda:
                torch.cuda.current_stream().synchronize()
            latency.append(time.monotonic() - tick)
            if progress is not None:
                progress(len(latency), sum(latency))
        x, a, logs, mu, std, v, r, done, valid, report = [
            torch.stack(col) for col in zip(*results, strict=True)
        ]
        assert length == len(x)
        adv, y = gae(r, torch.cat([v, p(self.x)[1][None]]), done, valid)
        stats = {
            "attempted": valid.numel(),
            "step_p95_s": float(np.quantile(latency, 0.95)),
            "step_p99_s": float(np.quantile(latency, 0.99)),
            "step_max_s": float(max(latency)),
            "violations": torch.stack(violations).sum(0).tolist(),
            "used": int(valid.sum()),
            "invalid": int((~valid).sum()),
            "falls": int(report[:, :, 7][valid].sum()),
            "reps": int(report[:, :, 8][valid].sum()),
            "resets": int(done.sum()),
            "retries": getattr(w.b, "retry_count", 0) - retry,
            "reward": float(r.sum() / w.b.n),
            "peak": float(report[:, :, 0][valid].max()) if valid.any() else None,
        }
        return tuple(z[valid] for z in (x, a, logs, mu, std, adv, y)), stats


def optimize(p, opt, data, epochs, size, seed, limit=0.02):
    x, a, logs, mu, std, adv, y = data
    n = len(x)
    if n < 2:
        raise ValueError("insufficient certified transitions")
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    actor = {k: v for k, v in p.named_parameters() if not k.startswith("value_net.")}
    origin = {k: v.detach().clone() for k, v in actor.items()}
    trunk = [k for k in actor if k.startswith("teacher.")]
    other = [k for k in actor if k not in trunk]
    gen = torch.Generator(device=x.device).manual_seed(seed)

    @torch.no_grad()
    def cost(idx):
        return kl_divergence(Normal(mu[idx], std[idx]), p(x[idx])[0]).sum(1).mean()

    with torch.no_grad():
        err = max(
            (p(x[i])[0].log_prob(a[i]).sum(1) - logs[i]).abs().max().item()
            for i in torch.arange(n, device=x.device).split(size)
        )
        if not np.isfinite(err) or err > 1e-5:
            raise ValueError(("old policy mismatch", err))
    steps = 0
    for _ in range(epochs):
        for idx in torch.randperm(n, device=x.device, generator=gen).split(size):
            d, v = p(x[idx])
            ratio = (d.log_prob(a[idx]).sum(1) - logs[idx]).exp()
            loss = (
                -torch.minimum(
                    adv[idx] * ratio, adv[idx] * ratio.clamp(0.8, 1.2)
                ).mean()
                + 0.5 * (y[idx] - v).square().mean()
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.values(), 0.5, error_if_nonfinite=True)
            torch.nn.utils.clip_grad_norm_(
                p.value_net.parameters(), 0.5, error_if_nonfinite=True
            )
            before = {k: v.detach().clone() for k, v in actor.items()}
            opt.step()
            steps += 1
            with torch.no_grad():
                delta = {k: v - before[k] for k, v in actor.items()}
                for k, v in actor.items():
                    v.copy_(before[k])
                # Bound changes from each parameter group in distribution
                # space. Verify the whole rollout again before release.
                for group in (trunk, other):
                    for k in group:
                        actor[k].add_(delta[k])
                    stepkl = kl_divergence(d, p(x[idx])[0]).sum(1).mean().item()
                    if not np.isfinite(stepkl):
                        raise ValueError("nonfinite proposal")
                    scale = min(1.0, (0.004 / max(1e-15, stepkl)) ** 0.5)
                    for k in group:
                        actor[k].copy_(before[k])
                        delta[k] *= scale
                for k, v in actor.items():
                    v.add_(delta[k])
                for j in range(16):
                    kl = cost(idx).item()
                    if 0 <= kl <= limit:
                        break
                    for k, v in actor.items():
                        v.lerp_(origin[k], 0.5)
                else:
                    raise ValueError("minibatch KL")
    with torch.no_grad():
        for j in range(16):
            kl = (
                sum(
                    cost(i) * len(i)
                    for i in torch.arange(n, device=x.device).split(size)
                ).item()
                / n
            )
            if 0 <= kl <= limit:
                break
            for k, v in actor.items():
                v.lerp_(origin[k], 0.5)
        else:
            raise ValueError("rollout KL")
        changes = [
            float(
                sum(
                    (actor[k] - origin[k]).square().sum()
                    for k in actor
                    if k.startswith(prefix)
                ).sqrt()
            )
            for prefix in ("teacher.pi.enc", "teacher.pi.dec", "head")
        ]
    return {"updates": steps, "log_error": err, "kl": kl, "change": changes}


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    ck = load(a.source)
    if ck.get("observation") != "wrap64":
        raise ValueError("need wrap64 BC")
    source = fingerprint(a.source)
    a.out.mkdir(parents=True, exist_ok=False)
    manifest = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    manifest.update(
        bc_sha256=source, student_sha256=fingerprint(a.student), knee_model=model_id()
    )
    (a.out / "run.json").write_text(json.dumps(manifest, indent=2))
    t = setup(a.goal, a.stance)
    try:
        e = t.env
        e.reset(seed=7)
        configure(e)
        np.testing.assert_array_equal(e.session.names, ck["names"])
        w = Worlds(
            t,
            a.goal,
            a.worlds,
            a.device,
            a.geometry,
            a.muscle,
            a.device == "cuda" and not a.contact_graph,
        )
        w.b.retry_limit = a.retry_limit
        if a.accelerate:
            w.accelerate(contact_graph=a.contact_graph)
    finally:
        e.close()
    for arm in a.arms:
        torch.manual_seed(a.seed)
        direct = arm == "direct"
        p = (Direct if direct else EndToEnd)(ck["state"], a.noise)
        if direct:
            init = torch.load(a.student, map_location="cpu", weights_only=True)
            if (
                init["source"] != source
                or init["kind"] != "direct"
                or init["knee_model"] != model_id()
            ):
                raise ValueError("student mismatch")
            p.load_state_dict(init["policy"])
        p = p.to(a.device)
        if not all(v.requires_grad for v in p.parameters()):
            raise ValueError("frozen parameter")
        opt = torch.optim.Adam(p.parameters(), lr=1e-5, eps=1e-5)
        stream = Stream(w, 2, p if direct and a.accelerate else None)
        gen = torch.Generator(device=a.device).manual_seed(a.seed)
        folder = a.out / arm
        folder.mkdir()
        total = 0
        for i in range(a.chunks):
            start = time.monotonic()
            z = torch.randn(
                (a.length, a.worlds, 438),
                dtype=torch.double,
                device=a.device,
                generator=gen,
            )
            data, s = stream.collect(p, a.length, z)
            total += s["used"]
            s["sample_s"] = time.monotonic() - start
            s["valid_per_s"] = s["used"] / s["sample_s"]
            s.update(arm=arm, chunk=i + 1, total=total)
            s.update(
                optimize(
                    p,
                    opt,
                    data,
                    1 if arm == "single" else a.epochs,
                    len(data[0]) if arm == "single" else a.batch,
                    a.seed + i,
                )
            )
            s["elapsed"] = time.monotonic() - start
            s["updated_per_s"] = s["used"] / s["elapsed"]
            print(json.dumps(s), flush=True)
            with (folder / "curve.jsonl").open("a") as f:
                print(json.dumps(s), file=f)
            torch.save(
                {
                    "kind": "direct" if direct else "interpolate",
                    "source": source,
                    "knee_model": model_id(),
                    "policy": p.state_dict(),
                    "epoch": i + 1,
                    "total": total,
                },
                folder / "pending.pt",
            )
            (folder / "pending.pt").replace(folder / "latest.pt")
        del p, opt, stream, data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "student", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--geometry", type=Path, required=True)
    cli.add_argument("--muscle", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    cli.add_argument(
        "--arms",
        nargs="+",
        choices=["single", "reuse", "direct"],
        default=["single", "reuse", "direct"],
    )
    cli.add_argument("--stance", default="400-30")
    cli.add_argument("--goal", type=int, default=400)
    cli.add_argument("--worlds", type=int, default=32)
    cli.add_argument("--length", type=int, default=32)
    cli.add_argument("--chunks", type=int, default=5)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--batch", type=int, default=256)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--noise", type=float, default=0.001)
    cli.add_argument("--retry-limit", type=int, default=262)
    cli.add_argument("--accelerate", action="store_true")
    cli.add_argument(
        "--contact-graph",
        action="store_true",
        help="experimental coupled acceleration and reaction warm start",
    )
    args = cli.parse_args()
    if args.contact_graph:
        args.accelerate = True
    if args.accelerate and args.device != "cuda":
        cli.error("--accelerate requires CUDA")
    if (
        min(
            args.worlds,
            args.length,
            args.batch,
            args.chunks,
            args.retry_limit,
            args.epochs,
        )
        < 1
    ):
        cli.error("all batch dimensions and iteration limits must be positive")
    run(args)
