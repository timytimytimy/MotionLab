"""Tiny diagnostic world model. No actor, critic, held-out human trials or external uploads."""

import sys
from pathlib import Path

import numpy as np
import torch
from native_report import save
from torch import nn
from wm_activation import Activation


def load(root):
    rows = []
    for seed in (201, 202, 203):
        with np.load(root / f"{seed}.npz", allow_pickle=False) as r:
            if r["seed"] != seed or bool(r["allow_training"]):
                raise ValueError("private diagnostic only")
            if rows:
                for key in ("model", "names", "compliant", "params"):
                    np.testing.assert_array_equal(rows[0][key], r[key])
            rows.append(dict(r))
    layer = Activation.from_cpu_trace(rows[0]["params"], rows[0]["names"])
    x, u, w = [
        torch.tensor(np.stack([r[k] for r in rows])) for k in ("x", "action", "impulse")
    ]
    if (
        x.shape != (3, 33, 1143)
        or u.shape != (3, 32, 436)
        or w.shape != (3, 32, 2)
        or not all(torch.isfinite(y).all() for y in (x, u, w))
    ):
        raise ValueError("trace")
    pred = layer(x[:, :-1, 271:707].flatten(0, 1), u.flatten(0, 1))
    torch.testing.assert_close(
        pred, x[:, 1:, 271:707].flatten(0, 1), atol=1e-12, rtol=0.0
    )
    return (
        x.float(),
        u.float(),
        w.float(),
        layer,
        torch.tensor(np.r_[np.ones(416, bool), rows[0]["compliant"]]),
    )


def integrate(q, v):
    r = q[..., 3:7]
    h = v[..., 3:6] * 0.005
    a = h.norm(dim=-1, keepdim=True)
    b = h * torch.sinc(a / torch.pi)
    c = a.cos()
    quat = torch.cat(
        (
            r[..., :1] * c - (r[..., 1:] * b).sum(-1, keepdim=True),
            r[..., :1] * b + c * r[..., 1:] + torch.linalg.cross(r[..., 1:], b),
        ),
        dim=-1,
    )
    return torch.cat(
        [q[..., :3] + v[..., :3] * 0.01, quat, q[..., 7:] + v[..., 6:] * 0.01], dim=-1
    )


def groups(t, widths):
    return torch.cat(
        [
            g.square().mean().sqrt().expand(w)
            for g, w in zip(t.split(widths, -1), widths, strict=True)
        ]
    ).clamp_min(torch.finfo(t.dtype).eps)


def features(x, a, u):
    return torch.cat([x, a, u], -1)


class Mini(nn.Module):
    def __init__(self, x, u, w, layer, mask, *, centered=False):
        super().__init__()
        self.layer = layer
        self.register_buffer("mask", mask)
        current = x[:, :-1]
        nxt = x[:, 1:]
        raw = features(current, nxt[..., 271:707], u)
        diff = torch.cat(
            [
                nxt[..., :136] - integrate(current[..., :136], current[..., 136:271]),
                nxt[..., 136:271] - current[..., 136:271],
                nxt[..., 707:] - current[..., 707:],
                w,
            ],
            -1,
        )
        self.register_buffer("mean", raw.mean((0, 1)))
        self.register_buffer(
            "spread",
            groups(raw - self.mean, [3, 4, 129, 3, 3, 129, 436, 436, 436, 436]),
        )
        self.register_buffer(
            "offset", diff.mean((0, 1)) if centered else torch.zeros_like(diff[0, 0])
        )
        self.register_buffer(
            "scale", groups(diff - self.offset, [3, 4, 129, 3, 3, 129, 436, 2])
        )
        self.net = nn.Sequential(
            nn.Linear(raw.shape[-1], 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, diff.shape[-1]),
        )

    def rollout(self, x, u):
        out = []
        contact = []
        for a in u.unbind(1):
            act = self.layer(x[:, 271:707], a)
            raw = features(x, act, a)
            y = self.net((raw - self.mean) / self.spread) * self.scale + self.offset
            q = integrate(x[:, :136], x[:, 136:271]) + y[:, :136]
            q = torch.cat(
                [q[:, :3], nn.functional.normalize(q[:, 3:7], dim=1), q[:, 7:]], -1
            )
            v = x[:, 136:271] + y[:, 136:271]
            f = (x[:, 707:] + y[:, 271:707]) * self.mask
            x = torch.cat([q, v, act, f], -1)
            out.append(x)
            contact.append(y[:, 707:])
        return torch.stack(out, 1), torch.stack(contact, 1)

    def cost(self, x, u, w):
        y, p = self.rollout(x[:, 0], u)
        e = y - x[:, 1:]
        z = torch.cat([e[:, :, :271], e[:, :, 707:], p - w], -1) / self.scale
        return torch.stack(
            [b.square().mean() for b in z.split([3, 4, 129, 3, 3, 129, 436, 2], -1)]
        ).mean()


def run(root, centered=False, callback=None):
    torch.manual_seed(61)
    torch.set_num_threads(1)
    x, u, w, layer, mask = load(root)
    tr = (x[:2], u[:2], w[:2])
    model = Mini(*tr, layer, mask, centered=centered)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    batch = [
        torch.cat([a[:, i : i + k] for i in range(25)])
        for a, k in zip(tr, [9, 8, 8], strict=True)
    ]
    for step in range(101):
        loss = model.cost(*batch)
        if not loss.isfinite():
            raise ValueError("loss")
        if step in (0, 10, 50, 100):
            with torch.no_grad():
                y, p = model.rollout(x[2:, 0], u[2:])
                for h in (1, 8, 16, 32):
                    err = y[0, h - 1] - x[2, h]
                    cv = x[2, 0, 7:136] + h * 0.01 * x[2, 0, 142:271]
                    slide = torch.zeros(129, dtype=torch.bool)
                    slide[[98, 99, 104, 105, 112, 113, 118, 119, 126, 127]] = True
                    cv_err = cv - x[2, h, 7:136]
                    yield {
                        "step": step,
                        "h": h,
                        "fit": float(loss),
                        "root_mm": float(1000 * err[:3].norm()),
                        "joint_mae_rad": float(err[7:136][~slide].abs().mean()),
                        "cv_mae_rad": float(cv_err[~slide].abs().mean()),
                        "slide_mm": float(1000 * err[7:136][slide].abs().mean()),
                        "cv_slide_mm": float(1000 * cv_err[slide].abs().mean()),
                        "fiber_mm": float(1000 * err[707:][mask].abs().mean()),
                        "impulse_error_Ns": float(
                            (p[0, :h] - w[2, :h]).sum(0).abs().max()
                        ),
                        "mean_baseline_Ns": float(
                            (w[:2].mean((0, 1)) - w[2, :h]).sum(0).abs().max()
                        ),
                        "impulse_mae_Ns": float((p[0, :h] - w[2, :h]).abs().mean()),
                        "negative_impulses": int((p[0, :h] < 0).sum()),
                        "finite": int(torch.isfinite(y[:, :h]).all()),
                    }
        if step == 100:
            if callback is not None:
                callback(model, x[2:, 0], u[2:])
            break
        opt.zero_grad()
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.net.parameters()):
            raise ValueError("gradient")
        opt.step()


if __name__ == "__main__":
    for mode in ("pilot", "centered"):
        save(Path(sys.argv[2]), mode, list(run(Path(sys.argv[1]), mode == "centered")))
