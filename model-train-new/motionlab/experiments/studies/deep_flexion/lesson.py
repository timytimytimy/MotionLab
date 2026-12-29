"""Joint on-policy feedback fitting with short native counterfactual rollouts.

A lesson is a measured improvement over the student's physical branch when
only the first excitation changes. Training cases enter the regression as a
batch. The fitted actor alone advances the training states. Deployment uses
the ordinary feedback head, without look-ahead, exemplars or a phase clock.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.data.search import initial
from motionlab.infra.native_batch import NativeBatch
from motionlab.training.trajectory_batch import Bundle
from .batch import pool
from .cohort import groups, protocol
from .evaluation import load
from .mixed import observations


def batch_response(x, y, ok):
    """Shared ridge update, regularization chosen by leaving a whole body out."""
    if x.shape[0] != y.shape[0] or x.ndim != 2 or y.ndim != 2 or ok.shape != (len(x),):
        raise ValueError("Expected a row per visited body")
    x, y = x[ok], y[ok]
    no = np.zeros((y.shape[1], x.shape[1]))
    if len(x) < 3:
        return no, 0.0
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite supervision")
    amplitude = np.linalg.norm(x, axis=1)
    scale = np.median(amplitude)
    if scale == 0:
        return no, 0.0
    norm = np.maximum(amplitude, scale)
    x, y = x / norm[:, None], y / norm[:, None]
    # The diagonal of (I-H) gives exact deletion errors for each ridge.
    u, w, vh = np.linalg.svd(x, full_matrices=False)
    penalty = np.logspace(-4, 1, 9)
    fit = (w * w) / (w * w + penalty[:, None])
    loo = (y - (u * fit[:, None, :]) @ (u.T @ y)) / (1 - fit @ (u * u).T)[:, :, None]
    score = np.linalg.norm(loo, axis=-1) ** 2
    best = np.argmin(score.mean(1))
    if np.mean(y * y) <= np.mean(loo[best] ** 2):
        return no, 0.0
    k = (vh.T * (w / (w * w + penalty[best]))) @ (u.T @ y)
    return k.T, penalty[best]


def decode(actor, code, state, previous):
    """Expose factors of the current neural command for training only."""
    net = actor.net
    body = net.body
    u, h, e, base = actor(state, code, previous, details="response")
    v = code[:, net.encoder.shape[1] :]
    extra = (v[:, :, None] * h[:, None]).flatten(1) @ net.response_map
    a, b = extra.split((body.axes.shape[1], body.response.shape[1]), dim=1)
    axes = (h @ body.axes + a).reshape(len(h), u.shape[1], -1)
    dim = axes.shape[-1]
    gain = (h @ body.response + b).reshape(len(h), dim, -1)
    drive = (e[:, -u.shape[1] :, None] * axes).sum(1)
    x = torch.cat((e[:, : -u.shape[1]], drive), 1)
    raw = base + (axes * (gain * x[:, None, :]).sum(-1)[:, None]).sum(-1)
    torch.testing.assert_close(raw.clamp(0, 1), u, rtol=1.0e-12, atol=1.0e-12)
    return h, x.numpy(), raw.numpy(), axes.numpy()


def legal(task, ds, native, load, baseline):
    return allowed(
        task,
        task.out(ds),
        np.array([d.xpos[task.out.a.head, 2] for d in ds]),
        native.margin,
        load,
        baseline,
    )


def allowed(task, data, head, margin, load, baseline):
    foot = slice(task.out.foot, task.out.hip)
    dis = (data[:, foot] - baseline[:, foot]).reshape(len(data), 4, 3)
    ok = (
        (head >= 0.7)
        & (margin >= 0)
        & (load[:, :, :2].min((1, 2)) > 0)
        & (load[:, :, 2].max(1) < 1)
        & (
            abs(data[:, task.c : task.c + 2] - baseline[:, task.c : task.c + 2]).max(1)
            < 0.03
        )
        & (np.linalg.norm(dis[:, :, :2], axis=2).max(1) < 0.03)
    )
    return ok, data


class Counterfactual:
    def __init__(self, models, states, reference, threads, horizon, goal):
        self.task = Bundle(models[0], reference, horizon, goal=goal)
        self.models = models
        self.ds = [initial(m, x) for m, x in zip(models, states, strict=True)]
        self.branch = [mj.MjData(m) for m in models]
        self.baseline = self.task.out(self.ds)

        def batch(ds):
            return NativeBatch(
                models[0], ds, threads, models=models, clearance_ids=self.task.out.a.idx
            )

        self.actual = batch(self.ds)
        self.scratch = batch(self.branch)
        self.transition_steps = 0
        self.search_steps = 0
        self.valid = np.ones(len(self.ds), dtype=bool)
        self.prefix = np.zeros(len(self.ds), dtype=int)

    def close(self):
        self.actual.close()
        self.scratch.close()

    def forecast(self, seq, t):
        for i, m in enumerate(self.models):
            mj.mj_copyData(self.branch[i], m, self.ds[i])
        states = []
        clean = self.valid.copy()
        for i, u in enumerate(seq):
            for _ in range(int(self.task.ref["ticks"][t + i])):
                load = self.scratch.integrate(u, active=self.valid)
                self.search_steps += int(self.valid.sum()) * 5
                good, f = legal(
                    self.task, self.branch, self.scratch, load, self.baseline
                )
                clean &= good
            states.append(f)
        return np.stack(states, axis=1), clean

    def advance(self, u, t):
        for _ in range(int(self.task.ref["ticks"][t])):
            f = self.actual.integrate(u, active=self.valid)
            self.transition_steps += int(self.valid.sum()) * 5
            valid, _ = legal(self.task, self.ds, self.actual, f, self.baseline)
            self.valid &= valid
            self.prefix += self.valid.astype(int)


class Batched(Counterfactual):
    def __init__(self, *args):
        super().__init__(*args)
        self.window = self.task.out.window(self.scratch)

    def forecast(self, seq, t):
        ticks = self.task.ref["ticks"][t : t + len(seq)]
        tape = self.window.collect(seq, ticks, active=self.valid, sources=self.ds)
        self.search_steps += int(self.valid.sum()) * int(sum(ticks)) * 5
        n, length, width = tape.shape
        x, head, margin, load = self.task.out.sampled(tape.reshape(n * length, width))
        ok, _ = allowed(
            self.task, x, head, margin, load, np.repeat(self.baseline, length, axis=0)
        )
        return x.reshape(n, length, -1)[:, np.cumsum(ticks) - 1], ok.reshape(
            n, length
        ).all(1) & self.valid


def proposal(task, g, error, pos, axes, late, i):
    # Convert measured probe coordinates to the active low-dimensional head.
    mapping = axes.T @ task.ref["axes"][i]
    response = np.einsum("ik,khd->ihd", mapping, g[: len(mapping)])
    return task.delta(response, error, pos, late, 12.0)[:, 0]


def evaluate_proposal(task, y0, y1, targets, legal1, late):
    first = np.sum(task.cost(y0 - targets, late) ** 2, axis=(1, 2))
    second = np.sum(task.cost(y1 - targets, late) ** 2, axis=(1, 2))
    ok = legal1 & (second < first) & np.isfinite(first) & np.isfinite(second)
    return ok, first, second


@torch.no_grad()
def learn(a):
    torch.set_num_threads(1)
    started = time.perf_counter()
    actor, cfg, _ = load(a.actor, a.archive)
    spec = json.loads((a.probes / "summary.json").read_text())
    block = cfg["block"]
    width = spec["cfg"]["width"]
    if (
        sha(a.probes / "responses.npz") != spec["sha"]
        or cfg["inputs"]["physics"] != spec["body"]
        or cfg["goal"] != spec["cfg"]["goal"]
        or cfg["condition"]["pitch"] != spec["cfg"]["pitch"]
    ):
        raise ValueError("Mismatch between neural policy and physical probes")
    with np.load(a.probes / "responses.npz", allow_pickle=False) as f:
        ref = dict(f)
    if (
        not 0 < a.horizon <= ref["J"].shape[1]
        or ref["ticks"].sum() != cfg["period"]
        or not np.all(ref["ticks"][:-1] == block)
    ):
        raise ValueError("Wrong horizon or decision interval")
    anchor = cfg["condition"].get("cohort_width", cfg["condition"]["width"])
    style = cfg["sources"].index(spec["teacher"])
    side = [anchor - 25, anchor, anchor + 25].index(width)
    choices = [(s, [ws[side]]) for s, ws in groups("rollin", anchor)]
    models, xs, tags, c = pool(
        a.web,
        a.archive,
        a.cache,
        choices,
        cfg["condition"]["pitch"],
        workers=a.setup_workers,
    )
    approved = protocol(anchor)["rollin"]
    if not set(tags).issubset(approved) or set(tags) & set(cfg["conditions"]):
        raise ValueError("Need new training subjects")
    code = actor.encode(torch.as_tensor(c))
    if not torch.all(actor.gate.predict(torch.as_tensor(c)) == style):
        raise ValueError("Techniques overlap on this training panel")
    n = len(models)
    a.out.mkdir(exist_ok=False, parents=True)
    backend = Batched if a.window else Counterfactual
    world = backend(models, xs, ref, a.threads, a.horizon, cfg["goal"])
    task = world.task
    before = world.baseline - ref["values"][0]
    h = None
    table = []
    nc = task.size
    changes = np.zeros((len(ref["ticks"]), nc, actor.body.response.shape[1] // nc))
    labels = []
    features = []
    masks = []
    begin = time.perf_counter()
    try:
        for i in range(len(ref["ticks"])):
            if not world.valid.any():
                break
            state = torch.as_tensor(observations(world.ds))
            h, x, raw, basis = decode(actor, code, state, h)
            targets, g = task.matrices(i, before)
            length = g.shape[1]
            forecast = np.repeat(ref["u"][i : i + length, None], n, axis=1)
            forecast[0] = raw.clip(0.0, 1.0)
            y0, clean0 = world.forecast(forecast, i)
            modes = proposal(
                task, g, y0 - targets, y0, basis[world.valid].mean(0), i >= 92, i
            )

            def motor(v):
                return (raw + np.einsum("ijk,ik->ij", basis, v)).clip(0.0, 1.0)

            forecast[0] = motor(modes)
            y1, clean1 = world.forecast(forecast, i)
            ok, c0, c1 = evaluate_proposal(task, y0, y1, targets, clean1, i >= 92)
            good = ok & world.valid
            # No rejected proposal or action predicted by the student is
            # treated as a successful label. These are local transitions.
            labels.append(modes.copy())
            features.append(x.copy())
            masks.append(good)
            gain, penalty = batch_response(x, modes, good)
            changes[i] = gain
            predicted = x @ gain.T
            accepted = int(good.sum())
            stat = dict(
                i=i,
                active=int(world.valid.sum()),
                valid_labels=accepted,
                regularizer=penalty,
                cost_before=float(c0[good].sum()),
                cost_after=float(c1[good].sum()),
                gain_norm=float(np.linalg.norm(gain)),
                update_norm=float(np.linalg.norm(predicted[world.valid])),
            )
            world.advance(motor(predicted), i)
            stat.update(
                remaining=int(world.valid.sum()),
                steps=world.transition_steps + world.search_steps,
            )
            table.append(stat)
            if i % 10 == 0:
                print(
                    i,
                    stat["active"],
                    accepted,
                    penalty,
                    stat["remaining"],
                    round(time.perf_counter() - begin, 2),
                    flush=True,
                )
    finally:
        world.close()
    path = a.out / "feedback.npz"
    np.savez_compressed(
        path,
        changes=changes,
        x=np.stack(features),
        y=np.stack(labels),
        mask=np.stack(masks),
    )
    write_csv(a.out / "curve.csv", table)
    info = dict(
        actor=sha(a.actor),
        backend=backend.__name__,
        threads=a.threads,
        workers=a.setup_workers,
        teacher=spec["teacher"],
        J=spec["sha"],
        style=style,
        width=width,
        source=sha(path),
        horizon=a.horizon,
        subjects=tags,
        period=cfg["period"],
        prefix=world.prefix.tolist(),
        measured=int(np.sum(masks)),
        updates=sum(r["regularizer"] > 0 for r in table),
        transitions=world.transition_steps,
        search=world.search_steps,
        setup_s=begin - started,
        total_s=time.perf_counter() - started,
    )
    store(a.out / "config.json", info)
    print(
        "finished",
        info["measured"],
        info["updates"],
        info["transitions"],
        info["search"],
        info["total_s"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("web", "archive", "actor", "probes", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--cache", type=Path, default=Path("runs/experiments/65/resets"))
    p.add_argument("--window", action="store_true")
    p.add_argument("--setup-workers", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--horizon", type=int, default=4)
    learn(p.parse_args())
