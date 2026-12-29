"""One-decision independent-noise survey with identical native resets and seeds."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.body.physics import mj
from motionlab.evaluation.atg_preview import TRACK
from motionlab.experiments.settings import defaults
from motionlab.experiments.tracking import Library, strict_terminal_mask
from motionlab.experiments.workspace import MIB, workdir
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest
from motionlab.tasks.tracking import PHASES, Targets
from motionlab.training.tracking_rollout import rollout

BASE = Path("runs/experiments/transformer-lattice")
LIBRARY = Path("runs/teacher-library-v2")
DONOR = Path("runs/experiments/65/donor/knee.npz")


def load(seed):
    torch.set_num_threads(1)
    args = argparse.Namespace(
        **dict(defaults["track"], device="native", seed=seed, threads=1, slots=None)
    )
    lib = Library(LIBRARY, DONOR, args)
    return args, lib


def environment(lib, world_cls=NativeWorld):
    models, lanes = [], []
    for s in lib.starts:
        m = lib.models[s.clip]
        if m not in models:
            models.append(m)
        lanes.append(models.index(m))
    world = world_cls(models[0], len(lanes), 1, subjects=(models, lanes))
    weight = torch.as_tensor(
        [-m.opt.gravity[2] * m.body_subtreemass[1] for m in world.models],
        dtype=world.dtype,
    )
    reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
    return reader, weight


def describe(lib, seed):
    return dict(
        seed=seed,
        library=digest(LIBRARY / "catalogue.json"),
        donor=digest(DONOR),
        torch=str(torch.__version__),
        numpy=np.__version__,
        mujoco=mj.__version__,
        threads=1,
        steps_per_tick=5,
        tick_ms=10,
        decision_ms=40,
        original_samples=len(lib.log),
        qualified=len(lib.starts),
        screening_physics_steps=len(lib.log) * 20,
        slots=[r["case"]["slot"] for r in lib.rows],
        split="train",
        model_initialization="fresh",
        updates=0,
    )


def aggregate(rows):
    return dict(
        n=len(rows),
        passed40=sum(r["pass40"] for r in rows),
        physics_steps=sum(r["ticks"] * 5 for r in rows),
        rms=float(np.sqrt(np.mean([r["rms"] ** 2 for r in rows]))),
        clipped=float(np.mean([r["clipped"] for r in rows])),
        mean_reward=float(np.mean([r["reward"] for r in rows])),
    )


def stratified(rows):
    return {
        name: aggregate([r for r in rows if name in ("all", r["phase"])])
        for name in ("all", *PHASES)
        if any(name in ("all", r["phase"]) for r in rows)
    }


@torch.no_grad()
def run(output, seed, repetitions, sigmas):
    t0 = perf_counter()
    with workdir(output, peak=8 * MIB) as out:
        args, lib = load(seed)
        out.json(
            "config.json",
            dict(describe(lib, seed), sigmas=sigmas, repetitions=repetitions),
        )
        out.csv("qualification.csv", lib.log)
        reader, weight = environment(lib)
        try:
            plan = Targets(reader.world, lib.clips, lib.starts, 1)
            summary = dict(setup_s=perf_counter() - t0, groups={})
            for sigma in sigmas:
                t1 = perf_counter()
                args.sigma = sigma
                policy = lib.fresh(args).eval()
                records = []
                for draw in range(repetitions):
                    stream = seed + 1 + draw
                    ep = rollout(
                        policy,
                        reader,
                        plan,
                        weight,
                        rng=torch.Generator().manual_seed(stream),
                    )
                    b = ep.batch
                    fail = strict_terminal_mask(ep)
                    rms = (b.issued[0] - b.mean[0]).square().mean(-1).sqrt()
                    clip = (b.issued[0] != b.raw[0]).float().mean(-1)
                    for i, start in enumerate(lib.starts):
                        records.append(
                            dict(
                                sigma=sigma,
                                stream=stream,
                                slot=lib.rows[start.clip]["case"]["slot"],
                                phase=PHASES[start.phase],
                                index=start.step,
                                ticks=int(4 * b.duration[0, i]),
                                pass40=not bool(fail[i]),
                                rms=float(rms[i]),
                                clipped=float(clip[i]),
                                reward=float(b.reward[0, i]),
                            )
                        )
                out.csv(f"sigma-{sigma:g}.csv", records)
                report = stratified(records)
                report["elapsed_s"] = perf_counter() - t1
                summary["groups"][str(sigma)] = report
                print(json.dumps([sigma, report]), flush=True)
            summary["wall_s"] = perf_counter() - t0
            out.json("summary.json", summary)
        finally:
            reader.world.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=str, default="screen-7")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument(
        "--sigmas", type=float, nargs="+", default=[0.02, 0.05, 0.10, 0.20, 0.35, 0.50]
    )
    a = parser.parse_args()
    if (
        Path(a.output).name != a.output
        or a.repetitions < 1
        or not all(0 < s < 1 for s in a.sigmas)
    ):
        parser.error(
            "Expected a new directory name, positive repeat count and valid scales"
        )
    run(BASE / a.output, a.seed, a.repetitions, a.sigmas)
