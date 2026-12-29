"""Report sensor prediction drift, memory and corrections without altering the actor."""

import argparse
from pathlib import Path
import numpy as np
import torch

from motionlab.data.artifacts import write_csv, sha, store
from motionlab.evaluation.metrics import simulate, result
from .batch import pool
from .evaluation import load, panel
from .motion import anatomy_metrics


@torch.no_grad()
def watch(m, actor, descriptor, initial, meta):
    code = actor.encode(torch.as_tensor(descriptor))
    net = actor.net
    hidden = None
    tracks = []

    def step(x):
        nonlocal hidden
        rank = net.encoder.shape[1]
        h0 = (
            torch.zeros(net.expected.shape[0], dtype=x.dtype)
            if hidden is None
            else hidden
        )
        design = torch.cat([x.new_ones(1), h0])
        shifted = (code[:rank, None] * design[None]).flatten() @ net.readout
        z = (x[net.body.indices] - net.body.center) / net.body.scale
        u, hidden = net(x, code, hidden)
        prediction = hidden @ net.expected + shifted[: len(z)]
        deviations = z - prediction
        residual = u - (hidden @ net.nominal + shifted[len(z) :]).clamp(0.0, 1.0)
        tracks.append([hidden.clone().numpy(), deviations.numpy(), residual.numpy()])
        return u

    episode = simulate(m, initial, step, meta["block"], meta["period"])
    grade = anatomy_metrics(m, episode, result(m, episode, meta["goal"]))
    return grade, [np.stack(series) for series in zip(*tracks, strict=True)]


def main(a):
    torch.set_num_threads(1)
    policy, cfg, _ = load(a.actor, a.archive)
    reference = cfg["condition"]
    poses = [
        (s, [w])
        for s, ws in panel("train", cfg)
        for w in ws
        if list(s.values()) == reference["shape"] and w == reference["width"]
    ]
    base, starts, _, measure = pool(
        a.web, a.archive, a.cache, poses, reference["pitch"]
    )
    ok, (h, _, _) = watch(base[0], policy, measure[0], starts[0], cfg)
    if not ok["atg_contact"]:
        raise ValueError("Lost donor")
    lines = []
    reports = []
    a.out.mkdir(parents=True, exist_ok=False)
    for shape, widths in panel(a.split, cfg)[: a.subjects]:
        bodies, starts, names, measure = pool(
            a.web, a.archive, a.cache, [(shape, widths)], reference["pitch"]
        )
        for m, x, case, c in zip(bodies, starts, names, measure, strict=True):
            verdict, (memory, error, du) = watch(m, policy, c, x, cfg)
            n = min(len(memory), 1 + verdict["uninterrupted_ticks"] // cfg["block"])
            signs = (np.sign(memory[:n]) != np.sign(h[:n])).sum(1)
            reports.append(
                dict(
                    case=case,
                    valid=verdict["uninterrupted_ticks"],
                    reason=verdict["first_failure"],
                    joint=verdict.get("nearest_joint", ""),
                    flips=int(signs.sum()),
                    first_change=int(np.argmax(signs > 0)) if signs.any() else -1,
                    max_delta=float(np.max(abs(memory[:n] - h[:n]))),
                    last_action_norm=float(np.linalg.norm(du[n - 1])),
                )
            )
            for i in range(n):
                lines.append(
                    dict(
                        case=case,
                        step=i,
                        changed=int(signs[i]),
                        memory_error=float(abs(memory[i] - h[i]).max()),
                        sensor_error=float(np.linalg.norm(error[i])),
                        command_change=float(np.linalg.norm(du[i])),
                    )
                )
            print(reports[-1], flush=True)
    write_csv(a.out / "steps.csv", lines)
    write_csv(a.out / "cases.csv", reports)
    store(
        a.out / "config.json",
        dict(model=sha(a.actor), split=a.split, subjects=a.subjects),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "actor", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--split", choices=("one", "blend", "dev", "far", "wings"), default="wings"
    )
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/65/resets"))
    p.add_argument("--subjects", type=int, default=2)
    main(p.parse_args())
