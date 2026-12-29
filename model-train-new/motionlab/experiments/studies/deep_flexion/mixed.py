"""Measure off-nominal student transitions for many physical bodies in one batch.

No policy update or use of evaluation subjects in this stage. Each recovery fork
is probed on the actual body that reached the state. In particular the student's
prediction is never used as supervision. Every condition supplies the same number
of opportunities at every action index. All branches share one decision clock.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from motionlab.body.anatomy import Anatomy, key, measurements
from motionlab.body.subjects import Shape
from motionlab.data.artifacts import sha, store
from motionlab.data.feedback import features
from motionlab.data.corrections import neighborhood, project
from motionlab.data.search import initial
from motionlab.infra.native_batch import NativeBatch
from motionlab.body.physics import mj
from .cohort import TRAIN, protocol
from .evaluation import load
from .anatomy import assemble, source, fingerprint


def arrange(count, lanes, seed, low, high, solo=False):
    if count < 2 or lanes < 3 or not 0 < low <= high <= 1:
        raise ValueError(
            "Need multiple bodies, at least 3 lanes per body and valid noise"
        )
    rng = np.random.default_rng(seed)
    # Every body receives the whole range, not one successive interval of sigma.
    grid = np.geomspace(low, high, lanes)
    sigma = np.concatenate([rng.permutation(grid) for _ in range(count)])
    return np.zeros(count, dtype=int) if solo else np.arange(count), sigma


def examples(archive, meta, bank, *, technique=False):
    cfg = json.loads((bank / "config.json").read_text())
    if (
        sha(bank / "impulses.npz") != cfg["samples"]
        or cfg["physics"] != meta["inputs"]["physics"]
        or cfg["mujoco"] != meta["mujoco"]
        or cfg["period"] != meta["period"]
        or cfg["block"] != meta["block"]
    ):
        raise ValueError("Wrong source for the common feedback coordinates")
    with np.load(bank / "impulses.npz", allow_pickle=False) as f:
        controls = [f["action"]]
        states = [f["obs"][:, :-2]]
        axes = f["Z"]
        ticks = f["ticks"]
    if (
        hashlib.sha256(np.repeat(controls[0], ticks, axis=0).tobytes()).hexdigest()
        != cfg["actions"]
    ):
        raise ValueError("Mismatched excitation basis")
    w = meta["condition"]["width"]
    partitions = protocol(meta["condition"].get("cohort_width", w))
    primary = cfg["trace"] == meta["inputs"]["data"]
    cases = meta["examples"]
    if technique:
        if cfg["trace"] not in meta.get("sources", []):
            raise ValueError("Unknown response source")
        selected = []
        for row in cases:
            folder = Path(row["folder"])
            opts = json.loads((folder / "config.json").read_text())
            if opts.get("source", opts["donor"]) == cfg["trace"]:
                if not primary:
                    w = opts["source_width"]
                selected.append(row)
        cases = selected
    elif not primary:
        raise ValueError("Different common response bank")
    names = [key(w, Shape())]
    if (
        names[0] not in meta["conditions"]
        or (primary and cfg["initial"] != meta["inputs"]["reset"])
        or hashlib.sha256(states[0][0].tobytes()).hexdigest() != cfg["initial"]
    ):
        raise ValueError("Different physical reference")
    eligible = set(sum([partitions[s] for s in TRAIN], []))
    tags = []
    models = []
    data = source(archive)
    model_cache = {Shape(): assemble(data)}
    models.append(model_cache[Shape()])
    for rec in cases:
        name = rec["case"]
        if not primary and name == names[0]:
            path = Path(rec["folder"]) / (name + ".npz")
            if sha(path) != rec["sha"]:
                raise ValueError("Different technique anchor")
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_allclose(f["states"], states[0], rtol=0, atol=1.0e-9)
                np.testing.assert_array_equal(f["control"], controls[0])
            continue
        if name not in eligible or name in names:
            raise ValueError("Use unique training conditions only")
        folder = Path(rec["folder"])
        path = folder / (name + ".npz")
        if sha(path) != rec["sha"]:
            raise ValueError("Changed teacher")
        _, *dims = map(float, name.split("-"))
        s = Shape(*dims)
        if s not in model_cache:
            model_cache[s] = assemble(data, s)
        m = model_cache[s]
        if fingerprint(m) != rec["body"]:
            raise ValueError("Body changed")
        with np.load(path, allow_pickle=False) as f:
            states.append(f["states"])
            controls.append(f["control"])
            np.testing.assert_allclose(
                measurements(m, states[-1][0]), f["condition"], atol=1.0e-12, rtol=0
            )
        names.append(name)
        models.append(m)
        tags.append(rec["sha"])
    registered = (
        [names[0]] + [r["case"] for r in cases if r["case"] != names[0]]
        if technique
        else meta["conditions"]
    )
    if (
        (names != registered or not set(names).issubset(meta["conditions"]))
        or not np.isfinite(controls).all()
        or np.min(controls) < 0
        or np.max(controls) > 1
    ):
        raise ValueError("Different training register or invalid control")
    return cfg, models, np.stack(states), np.stack(controls), axes, ticks, names, tags


def observations(ds):
    return np.column_stack(
        ([d.qpos for d in ds], [d.qvel for d in ds], [d.act for d in ds])
    )


@torch.no_grad()
def run(a):
    start = time.perf_counter()
    torch.set_num_threads(1)
    actor, meta, family = load(a.actor, a.archive)
    from .technique import ARCH

    if not family or meta["architecture"] not in ("conditional-muscle-v1", ARCH):
        raise ValueError("Expected a shared student")
    cfg, models, states, actions, axes, ticks, names, tags = examples(
        a.archive, meta, a.bank, technique=a.technique
    )
    order, sigma = arrange(len(models), a.lanes, a.seed, a.low, a.high, a.solo)
    n = len(order)
    k = len(sigma)
    students = np.repeat(np.arange(n), a.lanes)
    rows = order[students]
    unique = [models[i] for i in order]
    starts = [initial(m, states[i, 0]) for m, i in zip(unique, order, strict=True)]
    actual = [mj.MjData(models[i]) for i in rows]
    counter = [mj.MjData(models[i]) for i in rows]
    anatomy = Anatomy(models[0])
    live = slice(n, n + k)

    def feet(ds):
        return np.stack([d.xpos[anatomy.feet, :2] for d in ds])

    com0 = np.stack([d.subtree_com[1, :2] for d in starts])[students]
    foot0 = feet(starts)[students]
    cols, scale = features(models[0])
    ix = actor.body.indices.numpy()
    radius = np.stack(
        [neighborhood(x[:, ix] / actor.body.scale.numpy()) for x in states]
    )
    context = actor.encode(
        torch.tensor(
            np.stack([measurements(m, states[i, 0]) for i, m in enumerate(models)])
        )
    )
    code = context[rows]
    nominal = context[order]
    forward = None
    memory = None
    rng = np.random.default_rng(a.seed + 1)
    fresh = np.ones(k, bool)
    out = {key: [] for key in ("raw", "X", "Y", "fresh", "invalid", "remote")}
    a.out.mkdir(parents=True, exist_ok=False)
    pool = NativeBatch(
        models[0],
        starts + actual + counter,
        a.threads,
        models=unique + [models[i] for i in rows] * 2,
        clearance_ids=anatomy.idx,
    )
    setup = time.perf_counter()
    try:
        for t, length in enumerate(ticks):
            s = observations(starts)
            np.testing.assert_allclose(s, states[order, t], atol=1.0e-9, rtol=0)
            for j in np.flatnonzero(fresh):
                mj.mj_copyData(actual[j], models[rows[j]], starts[students[j]])
            for i, d, b in zip(rows, actual, counter, strict=True):
                mj.mj_copyData(b, models[i], d)
            if memory is not None and fresh.any():
                memory[fresh] = forward[students[fresh]]
            _, forward = actor(torch.tensor(s), nominal, forward)
            observed = observations(actual)
            pred, memory = actor(torch.tensor(observed), code, memory)
            err = observed - s[students]
            out["fresh"].append(fresh)
            out["raw"].append(err.astype(np.float32))
            out["X"].append(project(err, cols, scale, axes[t]))
            u = actions[order, t]
            sampled = (
                pred.numpy() + sigma[:, None] * rng.standard_normal((k, len(u[0])))
            ).clip(0, 1)
            control = np.vstack([u, sampled, u[students]])
            failed = np.zeros(k, bool)
            for _ in range(int(length)):
                f = pool.integrate(control)[live]
                failed |= (
                    (f[:, :, :2].min((1, 2)) <= 0)
                    | (f[:, :, 2].max(1) >= 1)
                    | (pool.margin[live] < 0)
                )
                failed |= np.asarray([d.xpos[anatomy.head, 2] < 0.7 for d in actual])
                failed |= np.linalg.norm(feet(actual) - foot0, axis=2).max(1) >= 0.03
                com = np.stack([d.subtree_com[1, :2] for d in actual])
                failed |= abs(com - com0).max(1) >= 0.03
            after = observations(starts)[students]
            j = min(t + 1, len(ticks) - 1)
            out["Y"].append(
                project(observations(counter) - after, cols, scale, axes[j])
            )
            deviation = (observations(actual) - after)[:, ix] / actor.body.scale.numpy()
            remote = np.linalg.norm(deviation, axis=1) >= radius[rows, j]
            out["remote"].append(remote)
            out["invalid"].append(failed)
            fresh = failed | remote
            if t % 20 == 0:
                print(
                    t,
                    len(rows),
                    int(fresh.sum()),
                    round(time.perf_counter() - setup, 2),
                    flush=True,
                )
    finally:
        pool.close()
    alive = ~np.array(out["fresh"])
    f = a.out / "branches.npz"
    np.savez_compressed(f, **out, sigma=sigma, body=rows)
    record = {
        key: cfg[key]
        for key in (
            "initial",
            "mujoco",
            "block",
            "interior",
            "history",
            "probe",
            "physics",
        )
    }
    record.update(
        reps=1,
        family=True,
        source=cfg["actions"],
        actor=sha(a.actor),
        data=sha(f),
        seed=a.seed,
        technique=a.technique,
        measured=[names[i] for i in order],
        register=names,
        examples=tags,
        replicas=a.lanes,
        low=a.low,
        high=a.high,
        hold_error=True,
        continuous_limits=True,
        mode="solo" if a.solo else "pooled",
        steps=int((n + 2 * k) * sum(ticks)),
        active=int(alive.sum()),
        invalid=int(np.sum(out["invalid"])),
        contributions=alive.reshape(len(ticks), n, -1).sum((0, 2)).tolist(),
        setup_s=setup - start,
        seconds=time.perf_counter() - setup,
    )
    store(a.out / "config.json", record)
    print(record["mode"], record["active"], record["steps"] * 5, record["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("archive", "bank", "actor", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--lanes", type=int, default=6)
    p.add_argument("--seed", type=int, default=66301)
    p.add_argument("--threads", type=int, default=5)
    p.add_argument("--low", type=float, default=0.0005)
    p.add_argument("--high", type=float, default=0.008)
    p.add_argument("--technique", action="store_true")
    p.add_argument("--solo", action="store_true")
    run(p.parse_args())
