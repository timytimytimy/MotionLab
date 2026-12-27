"""J1. Command-conditioned flexion PPO from the upstream KIT policy, without BC."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from high_knee import model_id
from lifters_stream import gae, optimize
from live_feedback import PreciseMuscles, fixture
from muscle_exploration import axis_scale
from torch import nn
from w0_weights import SHA
from web_body import KEY
from web_imitation import Native
from web_learn import setup

JOINTS = ("hip_flexion", "knee_angle", "ankle_angle")
TASKS = ("hip", "knee", "ankle", "stand")
TARGET = np.array([5.0, 5.0, 2.0])
COMMANDS = np.vstack((np.eye(3), np.zeros(3)))


def score(delta, command, support, tilt, fall, cost, selective=False):
    """Bilateral flexion relative to reset. Unrequested joints are free."""
    selected = command > 0
    target = TARGET * command
    gain = delta.min(1)
    if selected.any():
        progress = np.clip(gain[selected] / target[selected], -1.0, 1.0).mean()
        asym = (np.abs(delta[:, 0] - delta[:, 1])[selected] / target[selected]).mean()
        movement = progress - 0.1 * min(asym, 2.0)
        if selective and (~selected).any():
            # Reward a leading joint without prescribing a trajectory or locking others.
            other = np.maximum(gain[~selected] / TARGET[~selected], 0).mean()
            lead = np.clip(progress - other, 0, 1)
            movement += 0.5 * lead
    else:
        movement = -min(1.0, (np.abs(delta) / TARGET[:, None]).mean())
    if fall:
        return -5.0
    if not support:
        return -1.0
    return float(movement - min(abs(tilt) / 30, 1.0) ** 2 - 0.01 * cost)


def leverage_axes(e):
    """Use bilateral lever arms to shape covariance. No command or torque target."""
    import mujoco as mj
    from mechanics import arms

    live = e.session.live
    b = e.session.cache["reset"][0]
    m = e.m
    d = mj.MjData(m)
    d.qpos[:] = live.boundary[1].qpos
    mj.mj_step1(m, d)
    b.routes.apply(m, d)
    k = live.knee
    k.chart(d)
    # The same subspace for all commands, with both signs equally likely.
    full = np.vstack((arms(m, d, np.eye(m.nv))[b.ids], live.joint.matrix(m, d)))
    columns = np.array(
        [
            [list(k.keep).index(m.joint(j + "_" + side).dofadr[0]) for side in "rl"]
            for j in JOINTS
        ]
    )
    block = (full @ k.P)[:, columns].sum(2)
    if block.shape != (438, 3) or np.linalg.matrix_rank(block) != 3:
        raise ValueError("joint leverage rank")
    return torch.linalg.qr(torch.tensor(block), mode="complete").Q


def boundary_scale(base, axes, scales):
    """Reallocate exploration, preserving total pre-clip excitation variance."""
    variance = axes.square() @ scales.square()
    # Nonzero sensitivity even if a reset contains exact zero or one.
    gain = (base * (1 - base)).clamp_min(torch.finfo(base.dtype).eps).sqrt()
    return gain * (variance.sum() / (variance @ gain.square())).sqrt()


class Fresh(nn.Module):
    def __init__(self, t, x, mode, sigma, boundary=False):
        super().__init__()
        # Only these modules are inherited from setup(). No fitted Tracker head.
        self.teacher = nn.ModuleDict(
            {k: getattr(t.model, k) for k in ("pi", "hand", "shoulder")}
        ).double()
        for net in (
            self.teacher.pi.enc,
            self.teacher.pi.dec,
            self.teacher.hand,
            self.teacher.shoulder,
        ):
            net.requires_grad_(True)
        self.register_buffer("order", t.model.order.clone())
        self.register_buffer(
            "base", torch.tensor(t.env.bias.copy(), dtype=torch.double)
        )
        self.context = nn.Linear(3, 277, bias=False).double()
        self.head = nn.Linear(3, 438, bias=False).double()
        for block in [self.context, self.head]:
            nn.init.zeros_(block.weight)
        self.value_net = nn.Sequential(
            nn.Linear(438 + 3, 64), nn.Tanh(), nn.Linear(64, 1)
        ).double()
        self.log_std = nn.Parameter(torch.zeros(438, dtype=torch.double))
        o = torch.cat([x, x.new_zeros(1, 3)], 1)
        with torch.no_grad():
            y = self.logits(o)
            self.register_buffer("origin", y.clone())
        axes = torch.eye(438, dtype=torch.double)
        scales = torch.ones(438, dtype=torch.double)
        if mode == "latent":
            # Basis fixed during PPO, full support in the orthogonal complement.
            pi = self.teacher.pi
            with torch.no_grad():
                obs = pi.obs_norm(x[:, :2141])
                z = pi.enc(pi.goal_norm(x[:, 2141:2418])).tanh()

            def decode(latent):
                return pi.dec(torch.cat([latent, obs], 1))[0]

            j = torch.func.jacfwd(decode)(z)[:, 0].detach()
            mat = torch.cat([j, j.new_zeros(84, 32)], 0)[self.order]
            axes = torch.linalg.qr(mat, mode="complete").Q
            scales = axis_scale(438, 32)
        if mode in ("leverage", "scaled"):
            axes = leverage_axes(t.env)
            scales = axis_scale(438, 3)
        self.register_buffer(
            "head_gain",
            scales.square() if mode == "scaled" else torch.ones_like(scales),
        )
        self.register_buffer("axes", axes)
        self.register_buffer("std", sigma * scales)
        self.register_buffer(
            "gain",
            boundary_scale(self.base, axes, scales)
            if boundary
            else torch.ones_like(self.base),
        )

    def logits(self, x):
        b, g, h, s, _, command = x.split([2141, 277, 204, 64, 6, 3], 1)
        teacher = self.teacher
        pi = teacher.pi
        z = pi.enc(pi.goal_norm(g) + self.context(command)).tanh()
        common = pi.dec(torch.cat([z, pi.obs_norm(b)], 1))
        return torch.cat([common, teacher.hand(h), teacher.shoulder(s)], 1)[
            :, self.order
        ]

    def forward(self, x):
        c = x[:, -3:]
        f = ((self.logits(x) - self.origin) / 5).tanh()
        mean = (0.005 * f) @ self.axes + (self.head(c) @ self.axes) * self.head_gain
        v = self.value_net(torch.cat([f.detach(), c], 1)).flatten()
        return torch.distributions.Normal(mean, self.std * self.log_std.exp()), v

    def decode(self, a):
        return (self.base + (a @ self.axes.T) * self.gain).clamp(0, 1)


def angles(e):
    return np.degrees(
        [[e.fk.joint(j + "_" + side).qpos[0] for side in "rl"] for j in JOINTS]
    )


def lean(e):
    axis = e.fk.body("head").xpos - e.fk.body("pelvis").xpos
    return np.degrees(np.arctan2(axis[0], axis[2]))


@torch.no_grad()
def episode(stream, p, task, a, noise=None, save=None):
    stream.reset()
    e = stream.e
    c = COMMANDS[task]
    start = angles(e)
    inclination = lean(e)
    rows = []
    points = []
    q = [e.fk.qpos.copy()]
    act = [e.bias.copy()]
    u = []
    depth = []
    ended = False
    for i in range(a.decisions):
        x = torch.cat([stream.x, torch.tensor(c)[None]], 1)
        dist, v = p(x)
        sample = (
            dist.mean if noise is None else dist.mean + dist.stddev * noise[i : i + 1]
        )
        cmd = p.decode(sample)[0].numpy()
        r = 0.0
        for _ in range(a.hold):
            _, _, end, cut, info = e.step(cmd - e.bias)
            if not info["valid_transition"]:
                raise RuntimeError((TASKS[task], len(points), info))
            stream.ep.steps += 1
            gain = angles(e) - start
            tilt = lean(e) - inclination
            supported = bool(info["terms"]["feet"] > 0)
            fall = info["reason"] == "fall"
            val = score(gain, c, supported, tilt, fall, np.mean(cmd**2), a.selective)
            r += val
            points.append([*gain.flatten(), tilt, supported, val])
            if save is not None:
                q.append(e.fk.qpos.copy())
                act.append(e.session.live.drive.history[-1].copy())
                u.append(cmd.copy())
                depth.append(1000 * (e.z0 - e.com[2]))
            if end or cut:
                ended = True
                break
        rows.append(
            (
                x,
                sample,
                dist.log_prob(sample).sum(1),
                dist.mean,
                dist.stddev,
                v,
                x.new_tensor([r / a.hold]),
            )
        )
        if ended:
            break
        if i + 1 < a.decisions:
            stream.x = stream.read()
    pts = np.asarray(points)
    last = pts[-1, :6].reshape(3, 2)
    pair = last.min(1)
    good = not ended and bool(pts[:, 7].all())
    report = {
        "task": TASKS[task],
        "steps": len(pts),
        "support": float(pts[:, 7].mean()),
        "fall": fall,
        "reward": float(pts[:, 8].mean()),
        "bilateral": pair.tolist(),
        "mean": last.mean(1).tolist(),
        "hit": bool(good and task < 3 and pair[task] >= TARGET[task]),
        "max_tilt_deg": float(abs(pts[:, 6]).max()),
    }
    if save is not None:
        np.savez_compressed(
            save,
            qpos=q,
            act=act,
            u=u,
            depth=depth,
            metrics=pts,
            support=pts[:, 7],
            names=e.session.names,
            knee_model=model_id(),
            reason=info["reason"] if ended else "incomplete",
            command=c,
            target_deg=TARGET * c,
        )
    x, s, lp, m, std, v, r = map(torch.cat, zip(*rows, strict=True))
    done = torch.zeros(len(v), dtype=torch.bool)
    done[-1] = True
    adv, y = gae(r, torch.cat([v, v.new_zeros(1)]), done, torch.ones_like(done))
    return report, (x, s, lp, m, std, adv, y)


def responses(reports):
    """Compare each joint to the strongest alternative command, including rest."""
    if [r["task"] for r in reports] != list(TASKS):
        raise ValueError("missing or reordered command")
    matrix = np.array([r["bilateral"] for r in reports])
    if matrix.shape != (4, 3) or not np.isfinite(matrix).all():
        raise ValueError("invalid response matrix")
    margin = matrix.diagonal() - np.where(np.eye(4, 3), -np.inf, matrix).max(0)
    valid = all(r["support"] == 1 and not r["fall"] for r in reports)
    return {
        "matrix_deg": matrix.tolist(),
        "margin_deg": margin.tolist(),
        "supported_comparison": valid,
        "passed": [
            bool(valid and r["hit"] and gap > 0)
            for r, gap in zip(reports[:3], margin, strict=True)
        ],
    }


def dominant_fraction(reports):
    """Variance captured by one motion direction across supported episodes."""
    points = [r["bilateral"] for r in reports if r["support"] == 1 and not r["fall"]]
    if len(points) < 4:
        return None
    eigen = np.linalg.eigvalsh(np.cov((np.asarray(points) / TARGET).T))
    return float(eigen[-1] / eigen.sum()) if eigen.sum() > 0 else None


def restore(p, path, meta, n):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["round"] != n or state["meta"] != meta:
        raise ValueError("incompatible J1 checkpoint")
    p.load_state_dict(state["policy"])


def run(a):
    torch.set_num_threads(1)
    if KEY in os.environ or model_id() != "lai140-glmax2-lifters-v1":
        raise ValueError("J1 requires the standard lifters body")
    a.out.mkdir(parents=True, exist_ok=False)
    m = fixture(False).compile()
    t = setup(0, a.stance)
    try:
        stream = Native(t, (m, PreciseMuscles(m)))
        if t.env.action_map != "linear" or not t.env.hard_contact:
            raise ValueError("physics")
        torch.manual_seed(a.seed)
        p = Fresh(t, stream.x, a.mode, a.sigma, a.boundary)
        gen = torch.Generator().manual_seed(a.seed)
        opt = torch.optim.Adam(p.parameters(), lr=a.lr, eps=1e-5)
        meta = {
            **vars(a),
            "out": str(a.out),
            "model": model_id(),
            "source": SHA,
            "names": list(t.env.session.names),
            "target_deg": TARGET.tolist(),
        }
        (a.out / "run.json").write_text(json.dumps(meta, indent=2))

        def log(d):
            print(json.dumps(d), flush=True)
            with (a.out / "curve.jsonl").open("a") as f:
                print(json.dumps(d), file=f)

        explored = []
        for n in range(a.rounds + 1):
            if n == 0 or n == a.rounds or n % a.evaluate_every == 0:
                if n:
                    restore(p, a.out / "latest.pt", meta, n)
                reports = []
                for task in range(4):
                    report, _ = episode(
                        stream, p.eval(), task, a, save=a.out / f"{n}-{TASKS[task]}.npz"
                    )
                    log(dict(evaluation=n, **report))
                    reports.append(report)
                with (a.out / "responses.jsonl").open("a") as f:
                    print(json.dumps(dict(evaluation=n, **responses(reports))), file=f)
            if n == a.rounds:
                break
            data = []
            summaries = []
            start = time.monotonic()
            p.train()
            for _ in range(a.pairs):
                for task in range(3):
                    z = torch.randn(a.decisions, 438, dtype=torch.double, generator=gen)
                    for noise in (z, -z):
                        summary, batch = episode(stream, p, task, a, noise)
                        summaries.append(summary)
                        data.append(batch)
            train = tuple(torch.cat(tensors) for tensors in zip(*data, strict=True))
            result = optimize(p, opt, train, 3, len(train[0]), a.seed + n)
            with (a.out / "episodes.jsonl").open("a") as f:
                for item in summaries:
                    print(json.dumps({"round": n + 1, **item}), file=f)
            explored.extend(summaries)
            stats = dict(
                dominant_fraction=dominant_fraction(explored),
                round=n + 1,
                steps=sum(s["steps"] for s in summaries),
                decisions=len(train[0]),
                seconds=time.monotonic() - start,
                reward=np.mean([s["reward"] for s in summaries]),
                hits=sum(s["hit"] for s in summaries),
                **result,
            )
            log(stats)
            torch.save(
                {"policy": p.state_dict(), "round": n + 1, "meta": meta},
                a.out / "pending.pt",
            )
            (a.out / "pending.pt").replace(a.out / "latest.pt")
    finally:
        t.env.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--stance", default="native")
    cli.add_argument(
        "--mode", choices=["direct", "latent", "leverage", "scaled"], default="direct"
    )
    cli.add_argument(
        "--boundary",
        action="store_true",
        help="rescale excitation residuals and noise near boundaries",
    )
    cli.add_argument(
        "--selective", action="store_true", help="bonus for command-specific flexion"
    )
    cli.add_argument("--rounds", type=int, default=4)
    cli.add_argument("--pairs", type=int, default=1)
    cli.add_argument("--hold", type=int, default=4)
    cli.add_argument("--decisions", type=int, default=4)
    cli.add_argument("--evaluate-every", type=int, default=4)
    cli.add_argument("--seed", type=int, default=7)
    cli.add_argument("--sigma", type=float, default=0.008)
    cli.add_argument("--lr", type=float, default=1e-5)
    a = cli.parse_args()
    if (
        min(a.rounds, a.pairs, a.hold, a.decisions, a.evaluate_every) < 1
        or a.decisions * a.hold > 300
        or not 0 < a.sigma < 1
        or not 0 < a.lr < 1
    ):
        cli.error("bad budget")
    run(a)
