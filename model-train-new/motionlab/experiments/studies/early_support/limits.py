"""Counterfactual training masks for fixed real rollouts. No changes to the task."""

import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch
from motionlab.body.anatomy import stand_state
from motionlab.body.subjects import build, standing
from motionlab.data.artifacts import write_csv
from motionlab.infra.native import NativeWorld
from motionlab.models.short_history import ShortHistoryActor
from motionlab.tasks.squat import (
    control_intact,
    limit_scales,
    recovered_ticks,
    strict_terminal,
)
from motionlab.tasks.squat_observation import Perception


@torch.no_grad()
def inspect(m, initial, kind, lanes, threads, seed, ticks=100):
    torch.manual_seed(seed)
    net = ShortHistoryActor(mapping=kind if kind != "uniform" else "logit")
    net.initialize_stance(initial[-354:])
    rng = torch.Generator().manual_seed(seed)
    world = NativeWorld(m, lanes, threads, trace_limits=True)
    obs = Perception(m, initial, lanes)
    world.start(np.tile(initial, (lanes, 1)))
    widths = limit_scales(m)
    lo, hi = m.jnt_range[world.idx].T
    qs, metrics, changes = [], [], []
    u = None
    mask = (initial[-354:] < 1.0e-5) | (initial[-354:] > 1 - 1.0e-5)
    try:
        for i in range(ticks):
            if i % 4 == 0:
                if u is not None:
                    obs.end_interval(slice(None), world.x, u.numpy())
                mu = net(torch.from_numpy(obs.read(world.x)))
                noise = torch.randn(mu.shape, generator=rng) * net.log_std.exp()
                noise[0] = 0
                u = (
                    net.excite(mu + noise)
                    if kind != "uniform"
                    else torch.full_like(mu, 0.1, dtype=torch.double)
                )
                changes.append((u - net.excite(mu)).numpy()[:, mask])
            _, h = world.step(u)
            obs.record(
                slice(None),
                h.numpy()[:, :3],
                world.foot_delta,
                world.loads[:, :, :2].mean(1),
            )
            metrics.append(h)
            qs.append(world.joint_trace.numpy().copy())
    finally:
        world.close()
    q = np.stack(qs)
    margin = np.rad2deg(np.minimum(hi - q, q - lo))
    clearance = torch.from_numpy(margin.min(-1))
    y = torch.stack(metrics)
    assert torch.allclose(clearance.amin(-1), y[:, :, 8])
    good = control_intact(y)
    recovery = recovered_ticks(clearance, good, *widths)
    strict = ~strict_terminal(y)
    extension = strict | recovery
    rows = []
    for i in range(lanes):
        start = int(strict[:, i].long().cumprod(0).sum())
        extended = int(extension[:, i].long().cumprod(0).sum())
        hit = start < ticks and y[start, i, 8] < 0
        at = joint = ""
        onset = duration = max_deg = first_tick_deg = ""
        recovered = ""
        if hit:
            tr = margin[:, i].reshape(5 * ticks, -1)
            pos = np.flatnonzero(tr.min(-1) < 0)[0]
            j = int(tr[pos].argmin())
            joint = m.joint(int(world.idx[j])).name
            at = (pos + 1) * 2
            onset = -tr[pos, j]
            first_tick_deg = float(-y[start, i, 8])
            inside = np.flatnonzero(tr[pos:].min(-1) >= 0)
            recovered = int(bool(len(inside)))
            run = int(inside[0]) if recovered else len(tr) - pos
            max_deg = -tr[pos : pos + run].min()
            duration = 2 * run
        rows.append(
            dict(
                mapping=kind,
                lane=i,
                noisy=int(i != 0),
                ticks=ticks,
                strict=start,
                recovered_prefix=extended,
                extra_ticks=extended - start,
                joint=joint,
                onset_ms=at,
                onset_deg=onset,
                first_tick_deg=first_tick_deg,
                peak_deg=max_deg,
                observed_ms=duration,
                returned=recovered,
                width_deg=widths[0],
                max_ms=2 * widths[1],
                edge_rms=np.sqrt(
                    np.mean(
                        np.square(np.asarray(changes)[: max(1, (start + 3) // 4), i])
                    )
                )
                if kind != "uniform"
                else "",
            )
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lanes", type=int, default=129)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    m = build()
    x = stand_state(m, standing(m, args.web, 350))
    rows = []
    for kind in ("uniform", "logit", "tangent"):
        r = inspect(
            m, x, kind, 1 if kind == "uniform" else args.lanes, args.threads, args.seed
        )
        print(
            kind,
            r[0],
            Counter(v["joint"] for v in r[1:]),
            "extra ticks",
            sum(v["extra_ticks"] for v in r[1:]),
            flush=True,
        )
        rows.extend(r)
    write_csv(args.output, rows)
    print(
        "2ms steps",
        sum(r["ticks"] * 5 for r in rows),
        "seconds",
        time.perf_counter() - start,
    )


if __name__ == "__main__":
    main()
