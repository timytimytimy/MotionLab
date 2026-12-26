"""Train a reference-conditioned 438-excitation policy. No pose writes or torque outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dip_dynamics import direct
from squat_transfer import human, merge, open_body, read
from torch import nn


def excitation_proxy(a, params):
    # Best one-window excitation for estimated activations, not observed EMG.
    up, down, minimum = params.T
    lo = np.zeros_like(a[:-1])
    hi = np.ones_like(lo)
    for _ in range(16):
        u = (lo + hi) / 2
        x = a[:-1].copy()
        for _ in range(20):
            k = 0.5 + 1.5 * x
            x = np.maximum(
                minimum, x + 0.0005 * (u - x) / np.where(u > x, up * k, down / k)
            )
        lo, hi = np.where(x < a[1:], u, lo), np.where(x < a[1:], hi, u)
    return (lo + hi) / 2


class Tracker(nn.Module):
    def __init__(self, pi, actor):
        super().__init__()
        self.pi = pi.requires_grad_(False)
        self.hand = actor.hand
        self.shoulder = actor.shoulder
        self.register_buffer("order", actor.order.clone())
        self.register_buffer("offset", torch.zeros(438))
        self.register_buffer("spread", torch.ones(438))
        self.register_buffer("base", torch.zeros(438))
        self.register_buffer("scale", torch.ones(438))
        self.adapt = nn.Linear(438 + 32, 438)
        nn.init.zeros_(self.adapt.bias)
        nn.init.zeros_(self.adapt.weight)
        self.pi.enc[-1].requires_grad_(True)
        self.pi.dec[-1].requires_grad_(True)

    def logits(self, x, g, h, s, latent=None):
        z = self.pi.enc(self.pi.goal_norm(g))
        z = (z if latent is None else z + latent).tanh()
        core = self.pi.dec(torch.cat([z, self.pi.obs_norm(x)], 1))
        return torch.cat([core, self.hand(h), self.shoulder(s)], 1)[:, self.order], z

    def raw(self, x, g, h, s, latent=None):
        y, z = self.logits(x, g, h, s, latent)
        f = ((y - self.offset) / self.spread).tanh()
        return self.base + self.scale * (f + self.adapt(torch.cat([f, z], 1)))

    def forward(self, x, g, h, s):
        return self.raw(x, g, h, s).clamp(0, 1)

    def relative(self, env, br, goals):
        # Per-episode centering in excitation space. No feedback gains.
        with torch.no_grad():
            x, h, s = read(env, br)
            reference = self.raw(x, goals[:1], h, s)
            base = torch.Tensor(env.bias)

        def predict(x, g, h, s):
            return (base + (self.raw(x, g, h, s) - reference)).clamp(0, 1)

        return predict


def build(env, br, archive, data, stance):
    if tuple(env.session.names) != archive["names"]:
        raise ValueError("channel order")
    names = list(data["muscles"])
    if names != br.names[:416]:
        raise ValueError("muscle order")
    goals, state = human(data, br)
    torch.testing.assert_close(goals, archive["goals"])
    n = len(goals) - 1
    # Train only on muscles contributing to the reported leg moments.
    mask = np.max(abs(data["contribution"][:, 3:]), axis=(0, 1)) > 1e-5
    u = excitation_proxy(data["activation"], env.session.live.drive.base.params)
    anchors = archive["u"]
    # Pair the shallow demonstration with goals encoded from its own physical trace.
    x, h, s = [archive[k] for k in ("x", "h", "s")]
    shallow, _ = human({"qpos": stance["shallow"][: len(x), :136], "dt": 0.01}, br)
    samples = [(x, shallow, h, s, anchors, torch.ones_like(anchors))]

    def add(x, g, y, weight):
        target = torch.zeros(len(x), 438)
        target[:, :416] = torch.Tensor(y)
        w = torch.zeros_like(target)
        w[:, :416] = torch.Tensor(weight)
        # Local inputs unavailable offline, their target columns are masked.
        samples.append(
            (x, g, h[:1].expand(len(x), -1), s[:1].expand(len(x), -1), target, w)
        )

    add(
        archive["hx"][:-1],
        goals[:-1],
        u,
        mask[None, :] / (1 + abs(data["residual"][:-1, 3:]).max(1, keepdims=True)),
    )
    for clip in stance["clips"]:
        np.testing.assert_array_equal(clip["names"], names)
        g, state = human(clip, br)
        ids = br.cols[0]
        act = torch.Tensor(clip["act"][:, ids])
        prev = torch.Tensor(clip["u"][:, ids])
        # Plate loads are proxies only, not measurements of the alternative stance.
        touch = torch.zeros(n + 1, 4)
        touch[:, ::2] = torch.Tensor(data["wrench"][:, :, 2]).abs()
        body = br.feedback.read(state + (act, touch), prev)
        weight = (clip["u"].max(0) > 0)[None, :] / (
            1 + clip["residual"][1:, 3:].max(1, keepdims=True)
        )
        add(body[:-1], g[:-1], clip["u"][1:], weight)
    lengths = [len(sample[0]) for sample in samples]
    return [torch.cat(group) for group in zip(*samples, strict=True)], lengths


def episode_indices(lengths):
    if not lengths or min(lengths) < 1:
        raise ValueError("empty demonstration")
    return np.repeat(np.cumsum([0, *lengths[:-1]]), lengths)


def fit(model, rows, lengths, device, steps, relative=False):
    x, g, h, s, y, w = [a.to(device) for a in rows]
    model.to(device)
    if relative:
        index = torch.tensor(episode_indices(lengths), device=device)
    with torch.no_grad():
        raw, _ = model.logits(x, g, h, s)
        model.offset.copy_(raw.mean(0))
        model.spread.copy_(raw.std(0).clamp_min(0.01))
        model.base.copy_((w * y).sum(0) / w.sum(0))
        model.scale.copy_(
            (((y - model.base).square() * w).sum(0) / w.sum(0)).sqrt().clamp_min(0.0001)
        )
    opt = torch.optim.Adam(
        [
            {"params": model.adapt.parameters(), "lr": 0.003},
            {
                "params": [
                    p
                    for k, p in model.named_parameters()
                    if p.requires_grad and not k.startswith("adapt.")
                ],
                "lr": 0.0001,
            },
        ]
    )
    losses = []
    for i in range(steps + 1):
        if relative:
            raw = model.raw(x, g, h, s)
            out = (y[index] + (raw - raw[index])).clamp(0, 1)
        else:
            out = model(x, g, h, s)
        loss = (((out - y) / model.scale).square() * w).sum() / w.sum()
        if i in (0, steps):
            losses.append(float(loss.detach()))
            print(i, losses[-1], flush=True)
        if i == steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    return losses


@torch.no_grad()
def rollout(env, br, model, goals, depth):
    env.goal = depth
    live = env.session.live
    live.knee.native_newton = True
    live.knee.acceleration_solver = direct
    live.drive.base.vectorized = True
    trace = []
    for i in range(env.horizon):
        x, h, s = read(env, br)
        g = goals[min(i, len(goals) - 1)][None]
        u = model(x, g, h, s)[0].double().numpy()
        _, _, end, cut, info = env.step(u - env.bias)
        if info["valid_transition"]:
            trace.append(float(env.z0 - env.com[2]) * 1000)
        if end or cut:
            break
    return {
        "valid": len(trace),
        "peak": max([0] + trace),
        "reason": info["reason"],
        "success": bool(info["success"]),
    }


def run(a):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    env, br, pi = open_body()
    archive = torch.load(a.archive, map_location="cpu", weights_only=True)
    data = np.load(a.data)
    shallow = np.load(a.shallow)
    np.testing.assert_array_equal(shallow["names"], env.session.names)
    np.testing.assert_allclose(
        shallow["obs"][1 : 1 + len(archive["u"]), 709:1147], archive["u"], atol=1e-6
    )
    stance = {"shallow": shallow["obs"], "clips": [np.load(f) for f in a.clips]}
    rows, lengths = build(env, br, archive, data, stance)
    model = Tracker(pi, br.actor)
    g = archive["goals"]
    x, h, s = read(env, br)
    with torch.no_grad():
        torch.testing.assert_close(
            model.logits(x, g[:1], h, s)[0].sigmoid(), merge(pi, br, x, g[:1], h, s)
        )
    if a.random_backbone:
        # Keep observation normalization, data, adapter, and trainable layers matched.
        for module in [*pi.enc, *pi.dec]:
            if isinstance(module, nn.Linear):
                module.reset_parameters()
    loss = fit(model, rows, lengths, a.device, a.steps, a.relative)
    model.cpu().eval()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / "tracker.pt"
    torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    report = {
        "clips": [f.stem for f in a.clips],
        "random_backbone": a.random_backbone,
        "relative": a.relative,
        "loss": loss,
        "device": a.device,
        "samples": len(rows[0]),
        "steps": a.steps,
    }
    for label, goals in [
        ("human", g),
        ("static_goal", g[:1]),
        ("shallow", rows[1][: lengths[0]]),
    ]:
        if label != "human":
            env.reset(seed=7)
        policy = model.relative(env, br, goals) if a.relative else model
        report[label] = rollout(
            env,
            br,
            policy,
            goals,
            0.04 if label == "shallow" else float(archive["drop"].max()),
        )
        print(label, report[label], flush=True)
        (a.out / "results.json").write_text(json.dumps(report))
    env.close()


def compare(checkpoint, clip, relative=False):
    """Separate initialization from tracking. Only the first pose is used for reset."""
    torch.set_num_threads(1)
    torch.manual_seed(7)
    env, br, pi = open_body(stance=clip["qpos"][0])
    try:
        np.testing.assert_allclose(env.fk.qpos[3:], clip["qpos"][0, 3:], atol=1e-6)
        from copy import deepcopy

        model = Tracker(deepcopy(pi), deepcopy(br.actor))
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        goals, _ = human(clip, br)
        report = {}
        for name in ("adapted",) if relative else ("adapted", "original", "initial"):
            if name != "adapted":
                env.reset(seed=7)
            policy = {
                "adapted": model.eval(),
                "original": lambda x, g, h, s: merge(pi, br, x, g, h, s),
                "initial": lambda x, g, h, s: torch.tensor(env.bias)[None],
            }[name]
            if relative:
                policy = model.relative(env, br, goals)
            report[name] = rollout(env, br, policy, goals, 0.321)
        return report
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "archive", "shallow", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("clips", nargs="*", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--relative", action="store_true")
    p.add_argument("--random-backbone", action="store_true")
    args = p.parse_args()
    run(args)
