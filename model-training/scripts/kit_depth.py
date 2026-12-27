"""Depth-conditioned muscle policy and equivalence gate for the stock 354 model."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from kit_squat import mj, model
from kit_student import act, embed, evaluate, features, score

# COM displacement, COM relative to feet, velocity, four foot offsets, support.
CONTACT_DIM = 3 + 2 + 3 + 8 + 2
ADAPTED = ("offset", "weight", "sense")


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(p):
    """An exact embedding at initialization. The old policy isn't called in the loop."""
    net = {
        k: p[k].copy()
        for k in ("center", "prior", "period", "initial", "offset", "bias", "weight")
    }
    net["qin"], net["qout"] = p["Q"].copy(), p["Q"].copy()
    nu, rank = net["qin"].shape
    net["sense"] = np.zeros((rank, CONTACT_DIM + 2 * nu))
    for k in ADAPTED:
        net[k + "_slope"] = np.zeros_like(net[k])
    return net


class Policy:
    def __init__(self, net, goal):
        if not np.isfinite(goal) or goal <= 0:
            raise ValueError("depth in mm")
        self.net = net
        self.period = int(net["period"])
        t = np.arange(self.period) / self.period
        self.f = features(t, (len(net["offset"]) - 1) // 2)
        self.g = features(t, (len(net["weight"]) - 1) // 2)
        self.offset, self.weight, self.sense = (
            net[k] + ((goal - 160) / 20) * net[k + "_slope"] for k in ADAPTED
        )

    def raw(self, x, obs, i):
        p = self.net
        response = self.weight @ (embed(x, p["qin"]) - p["center"])
        y = self.g[i] @ response + self.f[i] @ p["bias"] + self.sense @ obs
        return p["prior"] + self.f[i] @ self.offset + p["qout"] @ y

    def batch(self, trace):
        return np.array(
            [
                self.raw(x, e, j % self.period)
                for j, (x, e) in enumerate(
                    zip(trace["states"][:-1], trace["obs"], strict=True)
                )
            ]
        )


def rollout(m, net, goal, reps):
    policy = Policy(net, goal)
    feet = [m.body(n + "_" + s).id for s in "rl" for n in ("calcn", "toes")]
    floor = m.geom("floor").id
    obs = []
    force = np.empty(6)
    c0 = f0 = None

    def forward(d, x, step):
        nonlocal c0, f0
        c = d.subtree_com[1]
        f = d.xpos[feet, :2]
        if c0 is None:
            c0, f0 = c.copy(), f.copy()
        support = np.zeros(2)
        for j, contact in enumerate(d.contact):
            a, b = contact.geom
            if floor in (a, b):
                body = m.geom_bodyid[b if a == floor else a]
                if body in feet:
                    mj.mj_contactForce(m, d, j, force)
                    support[feet.index(body) // 2] += (1 if a == floor else -1) * (
                        force[:3] @ contact.frame.reshape(3, 3)
                    )[2]
        mj.mj_subtreeVel(m, d)
        e = np.concatenate(
            (
                c - c0,
                c[:2] - f.mean(0),
                d.subtree_linvel[1],
                (f - f0).ravel(),
                support / 1000,
                d.act,
                d.ctrl,
            )
        )
        obs.append(e)
        return policy.raw(x, e, step).clip(0, 1)

    try:
        trace = evaluate(net, reps=reps, m=m, controller=forward)
    except RuntimeError as exc:
        if str(exc) != "solver":
            raise
        return {"solver_steps": len(obs)}
    trace["obs"] = np.array(obs)
    return trace


def passes(rows, count, goal):
    return len(rows) == count and all(
        row["passed"] and row["depth_mm"] <= goal + 5 for row in rows
    )


def compare(old, net, archive):
    """Compare clipped commands and changes on matched small state perturbations."""
    period = int(net["period"])
    if len(archive["u"]) != 30 * period or period != 261:
        raise ValueError("expected 30 complete 261-step cycles")
    policy = Policy(net, 160)
    rng = np.random.default_rng(7)
    worst = response = sensitivity = 0.0
    for j, (x, label) in enumerate(
        zip(archive["states"][:-1], archive["u"], strict=True)
    ):
        i = j % period
        e = rng.normal(size=policy.sense.shape[1])
        y = policy.raw(x, e, i).clip(0, 1)
        worst = max(worst, float(np.max(abs(y - label))))
        dx = x + rng.normal(0, 1e-4, size=x.shape)
        dx[3:7] /= np.linalg.norm(dx[3:7])
        dx[177:] = dx[177:].clip(0, 1)
        target = act(old, dx, i / period) - label
        change = policy.raw(dx, e, i).clip(0, 1) - y
        sensitivity = max(sensitivity, float(abs(target).max()))
        response = max(response, float(abs(change - target).max()))
    if max(worst, response) > 1e-9 or sensitivity == 0:
        raise ValueError((worst, response, sensitivity))
    return {
        "frames": len(archive["u"]),
        "max_output_error": worst,
        "max_response_error": response,
        "max_response": sensitivity,
    }


def check(source, out):
    start = time.monotonic()
    old = read(source / "policy.npz")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "init.npz"
    np.savez_compressed(path, **convert(old))
    net = read(path)
    summary = compare(old, net, read(source / "long.npz"))
    print(summary, flush=True)
    m = model()
    t = time.monotonic()
    run = rollout(m, net, 160, 3)
    elapsed = time.monotonic() - t
    np.savez_compressed(out / "baseline.npz", **run)
    rows = score(run, 160) if "u" in run else []
    summary.update(
        steps=len(run["u"]) if rows else run["solver_steps"],
        simulation_s=elapsed,
        total_s=time.monotonic() - start,
        source_sha=sha(source / "policy.npz"),
        init_sha=sha(path),
        engine=mj.__version__,
        rows=rows,
        passed=passes(rows, 3, 160),
    )
    (out / "check.json").write_text(json.dumps(summary, indent=2))
    print(summary)
    if not summary["passed"]:
        raise ValueError("initialization gate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    check(args.source, args.out)
