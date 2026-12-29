"""Decompose the initial learned command without ever injecting a state or a torque."""

from pathlib import Path
import argparse
import hashlib
from time import perf_counter
import torch

from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir
from motionlab.infra.decisions import native_trials
from .evaluation import load
from .panels import collect
from .population import Population
from .standing_audit import prefix
from .technique import measurements


def rms(x):
    return x.square().mean(-1).sqrt()


@torch.no_grad()
def analyze(a, run):
    torch.set_num_threads(1)
    start = perf_counter()
    actor, cfg, _ = load(a.weights, a.archive)
    m, x, info, c = collect(
        Population(a.archive, a.web, a.cache, workers=10), cfg, a.splits, [25.0]
    )
    z = torch.as_tensor(x)
    c = torch.as_tensor(measurements(actor, m, x, c))
    latent = actor.encode(c)
    net = actor.net
    _, h, err, nominal = net(z, latent, details="response")
    _, sens, raw, _ = net(z, latent, details="factors")
    base = h @ net.nominal
    delta = raw - nominal
    shift = (
        (z[:, net.body.indices] - net.body.center) / net.body.scale
        - h @ net.expected
        - err
    )
    reported = dict(
        features=rms(actor.features(c)),
        latent=rms(latent),
        shift=rms(shift),
        hidden=rms(h),
        saturated_hidden=(h.abs() > 0.99).sum(-1),
        sensor=rms(sens),
        base=rms(base),
        offset=rms(nominal - base),
        nominal=rms(nominal),
        feedback=rms(delta),
        unbounded=rms(raw),
        n_clip_nominal=((nominal <= 0) | (nominal >= 1)).sum(-1),
        n_clip=((raw <= 0) | (raw >= 1)).sum(-1),
    )
    rows = [
        dict(entry, **{k: v[i].item() for k, v in reported.items()})
        for i, entry in enumerate(info)
    ]
    # Three independent one-decision rollouts. Never used in deployment or as labels.
    timing = []
    for mode, u in (("policy", raw), ("nominal", nominal), ("shared", base)):
        command = u.clamp(0, 1).numpy()
        runs, stats = native_trials(
            m, x, lambda _: command, block=4, period=4, workers=18, shards=3, full=True
        )
        timing.append(stats)
        for row, trial in zip(rows, runs, strict=True):
            row[mode + "_ticks"] = prefix(trial)[0]
    run.csv("first.csv", rows)
    for s in a.splits:
        r = [v for v in rows if v["split"] == s]
        print(
            s,
            len(r),
            {
                k: sum(v[k + "_ticks"] == 4 for v in r)
                for k in ("policy", "nominal", "shared")
            },
        )
    run.json(
        "stats.json",
        dict(
            policy=sha(a.weights),
            initial=hashlib.sha256(x).hexdigest(),
            steps=sum(t["steps"] for t in timing),
            time=perf_counter() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("web", "archive", "weights", "cache", "out"):
        p.add_argument(n, type=Path)
    p.add_argument(
        "--splits", nargs="+", default=["rollin", "extended", "test", "outside"]
    )
    args = p.parse_args()
    with workdir(args.out) as run:
        analyze(args, run)
