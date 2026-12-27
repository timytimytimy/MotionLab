"""Trainable 438-output student. Teacher distances are used only for offline labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from lifters_rebase import precise_rows
from torch import nn
from web_ppo import EndToEnd, Trunk, fingerprint, load, model_id
from web_widths import corpus


class Direct(nn.Module):
    def __init__(self, state, noise):
        super().__init__()
        self.teacher = Trunk(state).double()
        self.noise = noise
        self.hidden = nn.Sequential(nn.Linear(2585, 1536), nn.Tanh()).double()
        self.head = nn.Linear(1536, 438, bias=False).double()
        self.log_shift = nn.Parameter(torch.zeros(438, dtype=torch.double))
        self.value_net = nn.Linear(1536, 1).double()
        nn.init.zeros_(self.value_net.weight)
        nn.init.zeros_(self.value_net.bias)
        for name, n in [
            ("offset", 2585),
            ("scale", 2585),
            ("center", 438),
            ("spread", 438),
        ]:
            self.register_buffer(name, torch.ones(n, dtype=torch.double))

    def features(self, x):
        return torch.cat(
            [self.teacher.pi.obs_norm(x[:, :2141]), self.teacher(x).tanh(), x[:, -6:]],
            1,
        )

    def encode(self, x):
        z = (self.features(x) - self.offset) / self.scale
        return self.hidden(3 * torch.tanh(z / 3))

    def parameters_for_action(self, x):
        h = self.encode(x)
        mean = self.center + self.spread * self.head(h)
        gain = mean.detach().abs() + 1 / 438
        return (
            mean,
            gain * self.log_shift.exp() * self.noise,
            self.value_net(h.detach()).flatten(),
        )

    def forward(self, x):
        mean, scale, value = self.parameters_for_action(x)
        return torch.distributions.Normal(mean, scale), value


def distill(a):
    torch.set_num_threads(2)
    torch.manual_seed(7)
    ck = load(a.source)
    if ck.get("observation") != "wrap64":
        raise ValueError("requires FP64 observation BC")
    raw, u, tasks, names = corpus(a.demos, conditioned=True)
    np.testing.assert_array_equal(names, ck["names"])
    if list(tasks.items()) != list(ck["tasks"].items()):
        raise ValueError("demo order")
    rows = precise_rows(raw[:, :2686].double().clone())
    with np.load(a.reset) as run:
        np.testing.assert_array_equal(run["names"], ck["names"])
        context = torch.tensor(run["context"]).expand(len(rows), -1).clone()
    context[:, -1] = ck["state"]["centers"][:, -1]
    teacher = EndToEnd(ck["state"], 0.001).eval()
    x = torch.cat([rows, context], 1)
    with torch.no_grad():
        torch.testing.assert_close(teacher(x)[0].mean, u, atol=1e-9, rtol=0)
        n = len(x)
        if a.extra:
            samples = torch.load(a.extra, map_location="cpu", weights_only=True)
            # Hold out the last rollout for error reporting.
            x = torch.cat([x, *[r[0] for r in samples[:-1]]])
            hold = samples[-1][0]
        else:
            hold = None
        y = teacher(x)[0].mean.clamp(0, 1)
    fit_direct(a, ck, x, y, n, hold=hold, teacher=teacher)


@torch.no_grad()
def goal_response(policy, resets, delta_mm):
    """Offline counterfactual, with all state channels held fixed."""
    if resets.ndim != 2 or resets.shape[1] != 2692 or not len(resets):
        raise ValueError("one initial observation per demonstration")
    if not np.isfinite(delta_mm) or delta_mm <= 0:
        raise ValueError("positive depth increment required")
    shifted = resets.clone()
    shifted[:, -1] += delta_mm / 1000
    inputs = torch.cat((resets, shifted))
    base, changed = policy(inputs)[0].mean.clamp(0, 1).chunk(2)
    h, h1 = policy.encode(inputs).chunk(2)
    return {
        "delta_mm": delta_mm,
        "rms": (changed - base).square().mean(1).sqrt().tolist(),
        "sign_changes": (h * h1 < 0).sum(1).tolist(),
        "saturation": (h.abs() > 0.999).double().mean(1).tolist(),
    }


def fit_direct(a, ck, x, y, n, *, hold=None, teacher=None, budget=None, lineage=None):
    # A fixed frame budget includes repeated visits on the smaller corpora.
    gradient_only = getattr(a, "gradient_only", False)
    if not gradient_only and budget is not None and budget < len(x):
        raise ValueError("select whole trajectories within the pilot budget")
    device = torch.device(getattr(a, "device", "cpu"))
    penalty = getattr(a, "readout_ridge", 1e-8)
    if penalty <= 0 or not np.isfinite(penalty):
        raise ValueError("positive readout ridge required")
    x, y = x.to(device), y.to(device)
    visits = torch.arange(budget or len(x)) % len(x)
    with torch.no_grad():
        p = Direct(ck["state"], 0.001).to(device)
        if not all(q.requires_grad for q in p.parameters()):
            raise ValueError("frozen student")
        initial = [v.detach().clone() for v in p.teacher.pi.enc.parameters()]
        z = p.features(x)
        p.offset.copy_(z.mean(0))
        p.scale.copy_(z.std(0).clamp_min(0.02))
        p.center.copy_(y.mean(0))
        p.spread.copy_(y.std(0).clamp_min(0.002))
        target = (y - p.center) / p.spread
    # Tune all modules on the teacher signals, then solve the final
    # linear regression in double precision to preserve demonstration accuracy.
    opt = torch.optim.Adam(p.parameters(), lr=1e-5)
    losses = []
    for _ in range(a.epochs):
        order = visits[torch.randperm(len(visits))]
        if gradient_only:
            # Split membership was fixed per trajectory before this SGD draw.
            lengths = torch.tensor([r["rows"] for r in lineage])
            start = lengths.cumsum(0) - lengths
            ids = torch.randint(len(lengths), (len(visits),))
            order = start[ids] + (lengths[ids] * torch.rand(len(visits))).long()
        for idx in order.split(192):
            loss = (p.head(p.encode(x[idx])) - target[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    with torch.no_grad():
        if a.codes and not gradient_only:
            # Fit a redundant binary encoding of the teacher actions.
            # The finite tanh margins reduce sensitivity to tiny input
            # perturbations. No codebook or demonstration at inference.
            z = 3 * torch.tanh((p.features(x) - p.offset) / p.scale / 3)
            z = torch.cat([z, torch.ones_like(z[:, :1])], 1)
            directions = torch.randn(438, 1536, dtype=z.dtype).to(device)
            # Adjacent teacher actions can share the same sign pattern.
            # Dither the projection before quantization to avoid collisions.
            projected = target @ directions
            code = (
                projected
                + 0.15
                * projected.std()
                * torch.randn(projected.shape, dtype=z.dtype).to(device)
            ).sign()
            if budget:
                # The same state gets the same latent code on repeated visits.
                z, code = z[visits], code[visits]
            g = z @ z.T
            g.diagonal()[: len(visits) if budget else n].add_(1e-8)
            g.diagonal()[len(visits) if budget else n :].add_(10.0)
            coef = z.T @ torch.linalg.solve(g, a.codes * code)
            p.hidden[0].weight.copy_(coef[:-1].T)
            p.hidden[0].bias.copy_(coef[-1])
        if not gradient_only:
            h = p.encode(x)[visits]
            gram = h @ h.T
            gram.diagonal()[:n].add_(penalty)
            gram.diagonal()[n:].add_(a.ridge)
            p.head.weight.copy_((h.T @ torch.linalg.solve(gram, target[visits])).T)
        predicted = p(x)[0].mean
        if not torch.isfinite(predicted).all():
            raise FloatingPointError("nonfinite fitted policy")
        error = predicted - y
        stats = {
            "labels": len(x),
            "visits": len(visits) * a.epochs,
            "steps": len(losses),
            "encoder_change": float(
                sum(
                    (q - v).square().sum()
                    for q, v in zip(p.teacher.pi.enc.parameters(), initial, strict=True)
                ).sqrt()
            ),
            "loss": torch.stack(losses).cpu().tolist() if losses else [],
            "device": str(device),
            "saturated_fraction": float((p.encode(x).abs() > 0.999).double().mean()),
            "readout_norm": float(p.head.weight.norm()),
            "demo_rmse": float(error[:n].square().mean().sqrt()),
            "demo_max": float(error[:n].abs().max()),
        }
        if lineage:
            starts = []
            offset = 0
            for entry in lineage:
                if not entry.get("recovery"):
                    starts.append(offset)
                offset += entry["rows"]
            if offset != len(x) or not starts:
                raise ValueError("inconsistent demonstration lengths")
            stats["goal_probes"] = [goal_response(p, x[starts], d) for d in (10, 20)]
        if hold is not None:
            err = p(hold)[0].mean.clamp(0, 1) - teacher(hold)[0].mean.clamp(0, 1)
            stats.update(
                held_rmse=float(err.square().mean().sqrt()),
                held_max=float(err.abs().max()),
            )
        print(stats, flush=True)
        with a.out.open("xb") as f:
            torch.save(
                {
                    "policy": p.state_dict(),
                    "source": fingerprint(a.source),
                    "knee_model": model_id(),
                    "stats": stats,
                    "lineage": lineage,
                    "kind": "direct",
                },
                f,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reset", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("demos", type=Path, nargs="+")
    cli.add_argument("--extra", type=Path)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--codes", type=float, default=0)
    cli.add_argument("--ridge", type=float, default=1e-8)
    distill(cli.parse_args())
