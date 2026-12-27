"""Distill a muscle skill from complete physical trials. No reference or clock at inference."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from environment import PERIOD, Sensors
from physics import arms, basis, gains, mj, model
from report import first_violation
from validation import evaluate, score


def coordinates(m, initial):
    d = mj.MjData(m)
    d.qpos[:] = initial[: m.nq]
    mj.mj_forward(m, d)
    a = initial[-m.na :].clip(0.01, 0.99)
    mat = arms(m, d, basis(m, d))[:, 6:] * gains(m, d)[:, None]
    return torch.tensor(
        np.linalg.qr(mat * np.sqrt(a * (1 - a))[:, None])[0], dtype=torch.float32
    )


def load_examples(source, cutoff=96):
    meta = json.loads((source / "manifest.json").read_text())

    def group(selected):
        parts = []
        for i, j in selected:
            with np.load(source / f"{i}-{j}.npz", allow_pickle=False) as data:
                parts.append(np.column_stack((data["x"], data["contact"], data["u"])))
        data = torch.from_numpy(np.stack(parts))
        if data.shape[1:] != (PERIOD, 887) or not data[..., :533].isfinite().all():
            raise ValueError("Expected complete observations for every control step")
        return data[..., :533], data[..., 533:]

    if meta["cycles"] != 2 or meta["mujoco"] != mj.__version__ or meta["goal"] != 120:
        raise ValueError(
            "Expected paired periods in the same engine and the 120 mm task"
        )
    accepted = set(map(tuple, meta["accepted"]))
    ids = [
        i
        for i in range(meta["episodes"] + 1)
        if (i, 0) in accepted and (i, 1) in accepted
    ]
    tr = [(i, j) for i in ids if i <= cutoff for j in range(2)]
    dev = [(i, j) for i in ids if i > cutoff for j in range(2)]
    if tr[:2] != [(0, 0), (0, 1)] or len(tr) < 4 or not dev:
        raise ValueError("Need clean and perturbed pairs and held-out trajectories")
    return group(tr), group(dev)


class Feedback(nn.Module):
    def __init__(self, q, mode, dim=192):
        super().__init__()
        self.register_buffer("q", q)
        self.mode = mode
        self.dim = dim
        d = 177 + q.shape[1] + 2
        self.register_buffer("center", torch.zeros(d))
        self.register_buffer("scale", torch.ones(d))
        self.register_buffer("bias", torch.zeros(354))
        self.register_buffer("amplitude", torch.ones(354))
        self.encoder = nn.Sequential(
            nn.Linear(d, dim), nn.SiLU(), nn.Linear(dim, dim), nn.SiLU()
        )
        self.head = nn.Linear(dim, 354)
        self.skip = nn.Linear(d, 354, bias=False)
        nn.init.zeros_(self.skip.weight)

    def embed(self, x):
        return torch.cat([x[..., :177], x[..., 177:531] @ self.q, x[..., 531:]], -1)

    def init(self, x, u):
        z = self.embed(x).reshape(-1, len(self.center))
        self.center.copy_(z.mean(0))
        self.scale.copy_(z.std(0).clamp_min(0.005))
        self.scale[-2:].clamp_min_(150)
        us = (u - x[..., 177:531] if self.mode == "delta" else u).reshape(-1, 354)
        self.bias.copy_(us.mean(0))
        self.amplitude.copy_(us.std(0).clamp_min(0.03 if self.mode == "abs" else 0.006))

    def forward(self, x):
        z = (self.embed(x) - self.center) / self.scale
        command = self.bias + self.amplitude * (
            self.head(self.encoder(z)) + self.skip(z)
        )
        if self.mode == "delta":
            command = command + x[..., 177:531]
        return command


def load_net(path):
    chk = torch.load(path, weights_only=True, map_location="cpu")
    if (
        chk.get("mujoco", mj.__version__) != mj.__version__
        or chk.get("goal", 120) != 120
    ):
        raise ValueError("Engine version or task differs from checkpoint")
    net = Feedback(chk["state"]["q"], chk["mode"], chk["dim"])
    net.load_state_dict(chk["state"])
    return net.eval()


@torch.no_grad()
def test(m, initial, net, reps=1):
    first = Sensors(m, initial[: m.nq])
    latest = None

    def update(f):
        nonlocal latest
        latest = f

    def action(d, x, i):
        if latest is None:
            d.ctrl[:] = d.act
            mj.mj_forward(m, d)
            update(first.initial_contact(d))
        obs = torch.from_numpy(np.concatenate((x, latest))).float()
        return net(obs).clip(0, 1).double().numpy()

    run = evaluate(
        {"initial": initial, "period": PERIOD}, action, reps, m, observe_contact=update
    )
    return run


def result(run, goal=120):
    step, why = first_violation(run["metrics"], run["loads"])
    n = (step - 1) // 5
    h = run["metrics"][:n, 2]
    row = score(run, goal)[0]
    return {
        "passed": row["passed"],
        "valid_ms": n * 10,
        "event": why,
        "drop_mm": h.max(initial=0),
        "end_mm": h[-1] if n else 0.0,
        "tail_speed": row["return_speed_mm_s"],
        "drift_mm": row["horizontal_mm"],
    }


def valid_labels(u, *, clean=True):
    keep = torch.isfinite(u).all(dim=-1)
    masked = torch.isnan(u).all(-1)
    if not (keep | masked).all() or not keep.any() or (clean and not keep[:2].all()):
        raise ValueError("Missing, partial or nonfinite teacher labels")
    return keep


def train(source, out, seed=7, mode="abs", mix="pairs", steps=18000, dim=192):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    (x, u), (vx, vu) = load_examples(source)
    usable = valid_labels(u)
    held = valid_labels(vu, clean=False)
    index_pool = None if usable.all() else usable.nonzero()
    initial = np.load(source / "initial.npy", allow_pickle=False)
    meta = json.loads((source / "manifest.json").read_text())
    config = {
        "mode": mode,
        "dim": dim,
        "mix": mix,
        "seed": seed,
        "mujoco": mj.__version__,
        "goal": meta["goal"],
        "updates": steps,
        "source_seed": meta["seed"],
        "push": meta["push"],
        "aggregate": meta["aggregate"],
        "train_labels": int(usable[:2].sum() if mix == "clean" else usable.sum()),
        "validation_labels": int(held.sum()),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    m = model()
    net = Feedback(coordinates(m, initial), mode, dim)
    net.init(x[:2], u[:2])
    opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)
    for step in range(1, steps + 1):
        n, t = x.shape[:2]
        j = torch.randint(t, (128,))
        a = torch.randint(n // 2, (128,)) * 2
        b = torch.randint(2, (128,))
        i = b if mix == "clean" else a + b
        if index_pool is not None and mix != "clean":
            i, j = index_pool[torch.randint(len(index_pool), (128,))].T
            b = i % 2
        # Match the corresponding undisturbed rep and tick, never as network inputs.
        index = torch.stack([b, i])
        xx = x[index, j]
        uu = u[index, j]
        pred = net(xx)
        err = (pred - uu) / net.amplitude
        mse = err.square().mean()
        pairs = (err[1] - err[0]).square().mean()
        loss = mse + (1.0 if mix == "pairs" else 0.0) * pairs
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step in (100, 500, 1000, 2000, steps) or step % 3000 == 0:
            with torch.no_grad():
                v = net(vx).clip(0, 1) - vu
                dev = float(v[held].square().mean().sqrt())
                run = test(m, initial, net)
                row = dict(
                    step=step,
                    loss=loss.item(),
                    dev=dev,
                    seconds=time.perf_counter() - start,
                    **result(run),
                )
                print(row, flush=True)
                with open(out / "log.jsonl", "a") as f:
                    print(json.dumps(row, ensure_ascii=False), file=f)
                torch.save(
                    {"state": net.state_dict(), "step": step, **config},
                    out / f"{step}.pt",
                )
                np.savez_compressed(out / f"{step}.npz", **run)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--mode", choices=["abs", "delta"], default="abs")
    p.add_argument("--mix", choices=["clean", "mixed", "pairs"], default="pairs")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--dim", type=int, default=192)
    train(**vars(p.parse_args()))
