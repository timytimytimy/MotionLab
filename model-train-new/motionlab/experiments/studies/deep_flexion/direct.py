"""One unmodified inference path for supported enrollment, rollout and native evaluation."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from motionlab.models.recurrent import MuscleGRU
from motionlab.models.causal import ActionTransformer
from motionlab.infra.decisions import native_trials
from motionlab.infra.sequences import SequencePool
from motionlab.data.artifacts import sha
from .closure import assessment
from .sequence_cases import digest

GOAL, PERIOD, BLOCK = 480.0, 461, 4


class Demonstrations:
    def __init__(self, folder):
        folder = Path(folder)
        self.meta = json.loads((folder / "source.json").read_text())
        with np.load(folder / "training.npz", allow_pickle=False) as data:
            self.x, self.u, self.c, self.index = (
                data[k] for k in ("x", "u", "condition", "indices")
            )
        self.keys = self.meta["tags"]
        if (
            len(set(self.keys)) != len(self.x)
            or len(self.x) != 70
            or self.x.shape[:2] != (70, 116)
            or self.u.shape != (70, 116, 354)
            or self.c.shape != (70, 6)
            or len(self.index) != 429
            or [digest(z) for z in (self.x, self.u, self.c)]
            != [self.meta[k] for k in ("states", "actions", "conditions")]
            or not np.isfinite(self.x).all()
            or not np.isfinite(self.c).all()
            or not (self.u.min() >= 0 and self.u.max() <= 1)
        ):
            raise ValueError("Invalid or unregistered training data")

    def random(self, seed, indices=slice(None), kind="gru"):
        # Fit normalization on training sequences only. Never deserialize a policy here.
        x = self.x[indices][:, :, self.index]
        scales = np.r_[np.full(38, 0.01), np.full(37, 0.12), np.full(354, 0.06)]
        center = x.mean((0, 1))
        scale = np.maximum(x.std((0, 1)), scales)
        structure = self.c[indices].mean(0)
        width = np.maximum(self.c[indices].std(0), [0.03, 0.016, 0.012, 0.02, 5.0, 5.0])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            if kind not in ("gru", "history", "single", "observations"):
                raise ValueError("Unknown policy")
            network = MuscleGRU if kind == "gru" else ActionTransformer
            options = (
                {}
                if kind == "gru"
                else dict(
                    local_only=kind == "single", use_action=kind != "observations"
                )
            )
            return network(
                *map(torch.as_tensor, (self.index, center, scale, structure, width)),
                354,
                **options,
            )

    def pool(self, actor):
        device = actor.center.device
        state = torch.as_tensor(
            self.x[:, :, self.index].transpose(1, 0, 2).copy(),
            device=device,
            dtype=torch.float32,
        )
        control = torch.as_tensor(
            self.u.transpose(1, 0, 2).copy(), device=device, dtype=torch.float32
        )
        c = torch.as_tensor(self.c, device=device, dtype=torch.float32)
        return SequencePool(
            state,
            state[0],
            c,
            control,
            torch.ones(state.shape[:2], dtype=torch.bool, device=device),
        )


class Driver:
    def __init__(self, actor, initial, condition):
        self.actor = actor
        self.device = actor.center.device
        self.origin = actor.select(torch.as_tensor(initial, device=self.device))
        self.condition = torch.as_tensor(condition, device=self.device)
        self.ctx = actor.context(self.condition, self.origin)
        self.memory = None

    @torch.no_grad()
    def __call__(self, x):
        obs = self.actor.select(torch.as_tensor(x, device=self.device))
        u, self.memory = self.actor(obs, self.ctx, self.memory)
        return u.cpu().double().numpy()


def read_actor(path, data, device):
    rec = torch.load(path, weights_only=True, map_location="cpu")
    if rec["source"] != data.meta["actions"] or rec["states"] != data.meta["states"]:
        raise ValueError("Training archive mismatch")
    network = {m.architecture: m for m in (MuscleGRU, ActionTransformer)}[
        rec["architecture"]
    ]
    model = network.restore(rec).eval().to(device)
    if "additional" in rec:
        model.additional = rec["additional"]
    return model


def publish(run, actor, data, name):
    checkpoint = dict(
        actor.record(), source=data.meta["actions"], states=data.meta["states"]
    )
    if hasattr(actor, "additional"):
        checkpoint["additional"] = actor.additional
    path = run.root / name

    def verify(p):
        other = read_actor(p, data, "cpu")
        for k, v in actor.state_dict().items():
            if not torch.isfinite(v).all() or not torch.equal(
                v.cpu(), other.state_dict()[k]
            ):
                raise ValueError("Model verification failed")

    run.disk.publish(
        name, 32 << 20, lambda f: torch.save(checkpoint, f), validate=verify
    )
    return sha(path)


@torch.no_grad()
def assess(actor, cases, *, name, workers=18, shards=4, chunk=96):
    rows = []
    rec = []
    start = time.perf_counter()
    for j in range(0, len(cases.keys), chunk):
        q = slice(j, j + chunk)
        model, x, c = cases.models[q], cases.initial[q], cases.condition[q]
        act = Driver(actor, x, c)
        trials, report = native_trials(
            model, x, act, block=BLOCK, period=PERIOD, workers=workers, shards=shards
        )
        result = assessment(model, trials, cases.keys[q], GOAL)
        for i, v in enumerate(result):
            rows.append(
                dict(
                    v,
                    policy=name,
                    reset=digest(x[i]),
                    split=cases.split[i + j],
                    axis_r=c[i, 4],
                    axis_l=c[i, 5],
                )
            )
        rec.append(report)
    timing = {
        k: sum(r[k] for r in rec)
        for k in ("inference_s", "physics_s", "steps", "decisions")
    }
    timing.update(total_s=time.perf_counter() - start)
    return rows, timing


def summarize(rows):
    return dict(
        n=len(rows),
        success=sum(r["atg_contact"] for r in rows),
        reached=sum(r["reached"] for r in rows),
        valid_s=float(np.mean([r["uninterrupted_ticks"] for r in rows])) * 0.01,
        survived=sum(r["uninterrupted_ticks"] == PERIOD for r in rows),
        peak_mm=float(np.median([r["physical_prefix_peak_mm"] for r in rows])),
    )
