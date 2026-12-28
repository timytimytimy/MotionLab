"""Frozen-policy sweep. Record motion spread before failure, never the padded tail."""

import argparse
import time
from pathlib import Path

import torch

from motionlab.body.subjects import build
from motionlab.data.artifacts import store, write_csv
from motionlab.data.cohort import labels
from motionlab.experiments.runtime import worlds
from motionlab.models import MusclePolicy
from motionlab.tasks import squat
from motionlab.training.sampling import collect

from .noise import Innovations
from .protocol import SIGMA, dispatch, inputs, modes


def records(batch, ids, names, m, tag, seed):
    values = batch.outcome["measures"]
    depth = values[..., 2]
    valid = batch.outcome["valid"]
    live = torch.arange(len(values), device=depth.device)[:, None] < valid
    peak = depth.masked_fill(~live, -torch.inf).argmax(0)
    # Keep lanes independent. Estimate bending diversity at the same elapsed time.
    t = 45  # 1.80 s, a diagnostic sample only
    pos = [
        m.joint(j + "_" + s).qposadr[0]
        for j in ("hip_flexion", "knee_angle", "ankle_angle")
        for s in "rl"
    ]
    q = torch.rad2deg(batch.state[t, :, pos].reshape(len(ids), 3, 2)).mean(-1)
    u = (batch.mean + batch.sigma * batch.noise).clamp(0, 1)
    du = u - batch.mean
    var = du.square().mean(-1)
    active = batch.active
    rho = (du[1:] * du[:-1]).mean(-1)
    power = 0.5 * (var[1:] + var[:-1])
    rmse = ((var * active).sum(0) / active.sum(0)).sqrt()
    adj = (rho * active[1:]).sum(0) / (power * active[1:]).sum(0).clamp_min(1e-15)
    z = depth[t * 4 - 1]
    dz = (z - depth[t * 4 - 5]) / 0.04
    before = valid >= 4 * t
    braked = (peak > 0) & (peak + 10 < valid) & (batch.outcome["depth"] > 350)
    fields = [
        "hit",
        "depth",
        "valid",
        "hip",
        "knee",
        "ankle",
        "drop",
        "speed",
        "peak_ms",
        "rms",
        "lag",
        "returned",
        "t_ok",
        "braked",
    ]
    cols = [
        batch.outcome["hit"],
        batch.outcome["depth"],
        valid,
        *q.T,
        z,
        dz,
        (peak + 1) * 10,
        rmse,
        adj,
        batch.outcome["returned"],
        before,
        braked,
    ]
    for i, vals in zip(ids.tolist(), torch.stack(cols, 1).tolist(), strict=True):
        data = dict(zip(fields, vals, strict=True))
        if not data["t_ok"]:
            for k in ("hip", "knee", "ankle", "drop", "speed"):
                data[k] = None
        if not data["braked"]:
            data["peak_ms"] = None
        yield dict(case=names[i], arm=tag, seed=seed, **data)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("tapes", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--pairs", type=int, default=256)
    a = p.parse_args()
    start = time.monotonic()
    torch.set_num_threads(1)
    net, meta, plan, _ = inputs()
    basis, info = modes(a.tapes, meta)
    a.out.mkdir(parents=True)
    flags = dispatch(a.device, a.pairs)
    store(a.out / "cohort.json", {"synergies": info, "backend": flags, "sigma": SIGMA})
    m = build(plan[0][0])
    print("setup", len(info["cases"]), info["explained"], flags, flush=True)
    with worlds(plan, Path("web"), Path("reset"), a.device, 4, a.pairs, **flags) as (
        env,
        x,
        c,
        schedule,
    ):
        actor = MusclePolicy(net).to(env.device).eval().requires_grad_(False)
        idx = schedule[0]
        print("ready", env.lanes, len(idx), time.monotonic() - start, flush=True)
        for tau in [0, 160, 720]:
            for axes in [False, True]:
                tag = ("modes" if axes else "independent") + str(tau)
                process = Innovations(tau, basis.to(env.device) if axes else None)
                rows = []
                for seed in a.seeds:
                    rng = torch.Generator(device=env.device).manual_seed(97 + seed)
                    batch = collect(
                        env,
                        actor,
                        meta,
                        x[idx],
                        c[idx],
                        SIGMA,
                        rng,
                        task=squat,
                        keep_metrics=True,
                        noise_process=process,
                    )
                    trials = list(records(batch, idx, labels(plan), m, tag, seed))
                    rows.extend(trials)
                    print(
                        tag,
                        seed,
                        int(batch.outcome["hit"].sum()),
                        sum(r["hit"] for r in trials if r["case"] == labels(plan)[0]),
                        round(time.monotonic() - start, 3),
                        flush=True,
                    )
                write_csv(a.out / (tag + ".csv"), rows)


if __name__ == "__main__":
    main()
