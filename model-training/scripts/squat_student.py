"""GPU latent imitation and supervised adaptation of the KIT muscle readout."""

import argparse
import json
from pathlib import Path

import torch
from squat_transfer import open_body, read
from torch import nn


class Student(nn.Module):
    def __init__(self, br):
        super().__init__()
        self.actor = br.actor
        self.actor.dec[-1].requires_grad_(True)
        self.register_buffer("mean", torch.zeros(438))
        self.register_buffer("scale", torch.ones(438))
        self.register_buffer("offset", torch.zeros(256))
        self.register_buffer("spread", torch.ones(256))

    def latent(self, x, task):
        # Match Command without host synchronization in the training loop.
        return self.actor.command.net(torch.cat([self.actor.norm(x), task], 1))

    def features(self, x, task):
        z = self.latent(x, task)
        return self.actor.dec[:-1](torch.cat([z, self.actor.norm(x)], 1))

    def predict(self, f, h, s):
        a = self.actor
        core = a.dec[-1](((f - self.offset) / self.spread).tanh())
        return torch.cat([core, a.hand(h), a.shoulder(s)], 1)[:, a.order]

    def forward(self, x, task, h, s):
        y = self.predict(self.features(x, task), h, s)
        return (self.mean + self.scale * y).clamp(0, 1)


def request(depth, bottom):
    return torch.stack(
        [torch.ones_like(bottom), torch.full_like(bottom, depth), bottom], 1
    )


def train(a):
    env, br, pi = open_body()
    d = torch.load(a.data, weights_only=True, map_location="cpu")
    if tuple(env.session.names) != d["names"]:
        raise ValueError("order")
    env.close()
    dev = a.device
    model = Student(br)
    if a.control == "random":
        for layer in model.actor.dec:
            if isinstance(layer, nn.Linear):
                layer.reset_parameters()
    depth = float(d["drop"].max())
    hx = d["hx"]
    task = request(depth, (torch.arange(len(hx)) >= int(d["drop"].argmax())).float())
    with torch.no_grad():
        teacher = pi.enc(pi.goal_norm(d["goals"])).tanh()
    model.to(dev)
    hx, task, teacher = [t.to(dev) for t in (hx, task, teacher)]
    log = {"device": dev, "seed": a.seed, "depth": depth, "frames": len(hx)}
    log["control"] = a.control
    # A within-clip interpolation check only; never a subject-generalization score.
    train_ids = torch.where(torch.arange(len(hx)) % 5 != 0)[0].to(dev)
    val_ids = torch.arange(0, len(hx), 5).to(dev)
    opt = torch.optim.Adam(model.actor.command.parameters(), lr=0.0005)
    for i in range(a.steps + 1 if a.control == "human" else 0):
        err = (model.latent(hx, task) - teacher).square().mean(1)
        loss = err[train_ids].mean()
        if i in (0, a.steps):
            log[f"z{i}"] = [float(loss.detach()), float(err[val_ids].mean().detach())]
        if i == a.steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(log, flush=True)
    x, h, s, u, bottom = [d[k].to(dev) for k in ("x", "h", "s", "u", "bottom")]
    with torch.no_grad():
        f = model.features(x, request(0.04, bottom))
        model.offset.copy_(f.mean(0))
        model.spread.copy_(f.std(0).clamp_min(0.01))
        model.mean.copy_(u.mean(0))
        model.scale.copy_(u.std(0).clamp_min(0.00001))
        targets = (u - model.mean) / model.scale
    opt = torch.optim.Adam(
        [
            *model.actor.dec[-1].parameters(),
            *model.actor.hand.parameters(),
            *model.actor.shoulder.parameters(),
        ],
        lr=0.002,
    )
    for i in range(a.steps + 1):
        y = model.predict(f, h, s)
        loss = (y - targets).square().mean()
        if i in (0, a.steps):
            log[f"u{i}"] = float(
                ((model.mean + model.scale * y).clamp(0, 1) - u).abs().mean().detach()
            )
        if i == a.steps:
            break
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.cpu()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("weights")
    a.out.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), a.out / "student.pt")
    print(log, flush=True)
    (a.out / "fit.json").write_text(json.dumps(log))


@torch.no_grad()
def evaluate(a):
    env, br, _ = open_body()
    model = Student(br)
    model.load_state_dict(
        torch.load(a.out / "student.pt", map_location="cpu", weights_only=True)
    )
    model.eval()
    env.goal = a.depth
    trace = []
    for t in range(env.horizon):
        x, h, s = read(env, br)
        u = model(x, request(env.goal, torch.Tensor([env.bottom])), h, s)
        _, _, end, cut, info = env.step(u[0].double().numpy() - env.bias)
        if info["valid_transition"]:
            trace.append(
                [
                    t + 1,
                    1000 * float(env.z0 - env.com[2]),
                    int(env.lock),
                    bool(env.bottom),
                ]
            )
        if end or cut:
            break
    report = {
        "depth": a.depth,
        "reason": info["reason"],
        "success": bool(info["success"]),
        "valid_steps": len(trace),
        "peak_mm": max([0] + [t[1] for t in trace]),
    }
    print(report, flush=True)
    (a.out / f"eval-{a.depth}.json").write_text(json.dumps(dict(**report, trace=trace)))
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--device", default="mps", choices=["cpu", "cuda", "mps"])
    p.add_argument("--control", choices=["human", "kit", "random"], default="human")
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--depth", type=float, default=0.04)
    p.add_argument("--seed", type=int, default=7)
    a = p.parse_args()
    if a.steps < 1 or not 0 < a.depth < float("inf"):
        p.error("invalid step count or depth")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if a.data:
        train(a)
    else:
        evaluate(a)
