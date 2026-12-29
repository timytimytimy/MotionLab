"""Compare additional demonstration updates to updates on verifiable recovery data."""

import argparse
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch
from motionlab.data.artifacts import sha
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.sequences import SequencePool
from motionlab.training.motor_ppo import MotorReplay
from motionlab.training.sequences import fit_step, imitation
from .direct import (
    Demonstrations,
    publish,
    read_actor,
    assess,
    summarize,
    full_sensors,
    measured,
)
from .direct_fit import tick, curve_file, expanded
from .direct_panel import legacy_eval
from .evaluation import load
from .fresh import policy_record, save
from .population import Population
from .sequence_cases import evaluation


def verified(folder, data):
    report = json.loads((folder / "summary.json").read_text())
    meta = json.loads((folder / "config.json").read_text())
    path = folder / "corrections.npz"
    if (
        meta["source"] != data.meta
        or report["source"] != data.meta["states"]
        or report["origin"] != meta["origin"]
        or report["labels"] != sha(path)
        or report["oracle_n"] != report["oracle_retained"]
        or not report["audited"]
    ):
        raise ValueError("Invalid branch provenance or failed qualification")
    with np.load(path, allow_pickle=False) as arr:
        x, u, y, b, v = [
            arr[k] for k in ("state", "issued", "target", "valid", "alive")
        ]
    if (
        x.shape[1:] != (len(data.keys), data.x.shape[-1])
        or u.shape != y.shape
        or u.shape != (*x.shape[:2], data.u.shape[-1])
        or x.shape[:2] != b.shape
        or v.shape != b.shape
        or b.dtype != bool
        or v.dtype != bool
        or not np.array_equal(x[0], data.x[:, 0])
        or not np.isfinite(x).all()
        or not np.isfinite(u).all()
        or not np.isfinite(y).all()
        or min(u.min(), y.min()) < 0
        or max(u.max(), y.max()) > 1
        or b[0].any()
        or (b & ~v).any()
        or (v[1:] & ~v[:-1]).any()
        or np.any(y[~b])
        or np.any((u[b] == y[b]).all(-1))
        or not b.any()
        or b.sum() != report["accepted"]
    ):
        raise ValueError("Corrupted or misaligned teacher labels")
    return report, (x, u, y, b)


def courses(data, sources, device, old, *, demonstrations=None, measure=None):
    def batch(x, y, mask, applied, c, keys):
        def convert(a):
            return torch.as_tensor(
                np.ascontiguousarray(a),
                device=device,
                dtype=torch.float64 if old else torch.float32,
            )

        if measure is not None:
            x, c = measure(keys, x, c)
        state = convert(x if old or measure is not None else x[:, :, data.index])
        return SequencePool(
            state,
            state[0],
            convert(c[:, :4] if old else c),
            convert(y),
            torch.as_tensor(mask, device=device),
            convert(applied),
        )

    examples = demonstrations if demonstrations is not None else data
    x = examples.x.transpose(1, 0, 2)
    u = examples.u.transpose(1, 0, 2)
    primary = batch(
        x, u, np.ones(x.shape[:2], dtype=bool), u, examples.c, examples.keys
    )
    if not sources:
        return primary, primary, []
    aux = []
    tags = []
    reports = []
    for folder in sources:
        rec, (obs, issued, label, valid) = verified(folder, data)
        ids = valid.any(0)
        if rec["labels"] in [s["labels"] for s in reports]:
            raise ValueError("Repeated recovery batch")
        reports.append(rec)

        def pad(y):
            if len(y) > len(x):
                raise ValueError("Longer than the training task")
            z = y[:, ids]
            return np.concatenate([z, np.repeat(z[-1:], len(x) - len(y), axis=0)])

        mask = pad(valid)
        mask[len(valid) :] = False
        tags.extend(k for k, keep in zip(data.keys, ids, strict=True) if keep)
        aux.append((pad(obs), pad(label), mask, pad(issued), data.c[ids]))
    return (
        primary,
        batch(
            *(
                np.concatenate(group, axis=dim)
                for group, dim in zip(
                    zip(*aux, strict=True), (1, 1, 1, 1, 0), strict=True
                )
            ),
            keys=tags,
        ),
        reports,
    )


class LegacyImitation(MotorReplay):
    def forward(self, state, ctx, memory=None):
        raw, h = super().forward(state, ctx, memory)
        return raw.clamp(0, 1), h


def correct(a, run):
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    dev = a.device
    start = tick(dev)
    data = Demonstrations(a.data)
    if a.legacy:
        actor, cfg, _ = load(a.policy, a.archive)
        if (
            cfg["conditions"] != data.keys
            or cfg["inputs"] != data.meta["physical"]
            or actor.attributes is not None
        ):
            raise ValueError("Use the matching fresh legacy fit")
        model = LegacyImitation(actor.to(dev), "full", 1)
    else:
        actor = read_actor(a.policy, data, dev)
        model = actor
    model.train()
    pop = Population(a.archive, a.web, a.cache)
    demonstrations = expanded(data, pop, a.extend) if a.extend else data
    if getattr(actor, "additional", None) != demonstrations.meta.get("additional"):
        raise ValueError(
            "Preserve the exact registered demonstration set when correcting"
        )
    base, extra, sources = courses(
        data,
        a.branches,
        dev,
        a.legacy,
        demonstrations=demonstrations,
        measure=partial(measured, actor, pop) if full_sensors(actor) else None,
    )
    rate = a.rate
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=rate,
        eps=1e-9,
        fused=dev.startswith("cuda"),
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, a.steps, eta_min=rate * 0.05
    )
    g = torch.Generator(device=dev).manual_seed(a.seed)
    config = dict(
        origin=sha(a.policy),
        source=demonstrations.meta,
        sources=sources,
        steps=a.steps,
        seed=a.seed,
        batch=a.batch,
        lr=rate,
        legacy=a.legacy,
    )

    def sample(pool, n):
        return pool.select(torch.randint(pool.count, (n,), device=dev, generator=g))

    def observe(pool):
        with torch.no_grad():
            return float(
                imitation(
                    model, pool.select(torch.arange(pool.count, device=dev))
                ).sqrt()
            )

    contribution = None
    if a.balance:
        if not sources:
            raise ValueError("Balancing requires two data sources")
        factor = min(1.0, (observe(base) / max(observe(extra), 1e-12)) ** 2)
        if not factor > 0:
            raise ValueError("No nonzero reference error")
        contribution = torch.ones(a.batch, device=dev)
        contribution[a.batch // 2 :] = factor
        config["recovery_weight"] = factor
    run.json("config.json", config)
    curve = []
    train_s = 0.0
    t = tick(dev)
    for step in range(a.steps + 1):
        if step:
            first = sample(base, a.batch // 2)
            second = sample(extra, a.batch - a.batch // 2)
            mixed = tuple(
                torch.cat([x, y], dim)
                for x, y, dim in zip(first, second, base.dims, strict=True)
            )
            loss = fit_step(model, opt, mixed, contribution=contribution)
            schedule.step()
        if step in (0, 1, a.steps) or step % 64 == 0:
            train_s += tick(dev) - t
            row = dict(
                step=step,
                original_rms=observe(base),
                extra_rms=observe(extra),
                train_s=train_s,
                loss=float(loss) if step else None,
            )
            print(row, flush=True)
            curve.append(row)
            curve_file(run, curve)
            t = tick(dev)
    summary = dict(
        start=config["origin"],
        train_s=train_s,
        peak_mib=torch.cuda.max_memory_allocated() / MIB
        if dev.startswith("cuda")
        else 0,
        seed=a.seed,
        steps=a.steps,
        search_batches=len(sources),
        search_steps=sum(
            sum(
                r[k]
                for k in (
                    "teacher_steps",
                    "student_steps",
                    "gpu_steps",
                    "native_search_steps",
                )
            )
            for r in sources
        ),
    )
    if a.legacy:
        summary["policy"] = save(run, "policy.pt", policy_record(actor, cfg))
        restored, cfg, _ = load(run.root / "policy.pt", a.archive)
    else:
        summary["policy"] = publish(run, actor, data, "policy.pt")
        restored = read_actor(run.root / "policy.pt", data, "cpu")
    summary["fit_wall_s"] = tick(dev) - start
    records = []
    for label in ("saved", "dev"):
        batch = evaluation(pop, label, data.keys, data.x)
        if a.legacy:
            rows, timing = legacy_eval(restored, cfg, batch, "legacy-mix", a.workers)
        else:
            rows, timing = assess(
                restored, batch, name="mix" if sources else "more", workers=a.workers
            )
        records.extend(rows)
        summary[label] = dict(**summarize(rows), timing=timing)
        print(label, summary[label], flush=True)
    run.csv("evaluation.csv", records)
    summary["elapsed_s"] = tick(dev) - start
    run.json("summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "data", "cache", "policy", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--branches", type=Path, nargs="+", default=[])
    p.add_argument("--extend", nargs="+", type=Path)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--rate", type=float, default=2e-5)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if a.steps <= 0 or a.rate <= 0 or a.batch < 2:
        p.error("Invalid update budget")
    with workdir(a.out, peak=(512 if a.legacy else 80) * MIB) as run:
        correct(a, run)
