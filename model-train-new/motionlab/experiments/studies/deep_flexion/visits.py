"""Measure student deviations on reachable training examples with paired scratch branches."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from motionlab.body.subjects import Shape
from motionlab.data.artifacts import sha
from motionlab.data.feedback import features
from motionlab.data.corrections import neighborhood
from motionlab.data.transition_visits import collect
from motionlab.data.search import initial
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.continuations import snapshots
from motionlab.infra.forks import cuda_world
from motionlab.infra.projection import StaticProduct
from motionlab.models.inference import Conditional
from motionlab.tasks.squat import strict_terminal
from .cohort import correction_roster
from .population import Population
from .evaluation import load
from .refit import read_batches
from .fresh import ANCHORS
from .technique import measurements


CELLS = ("rollin-25", "rollin-26", "extended-25", "extended-26")


def matched(pool, roster, seed):
    """A 2 x 2 supplementary panel using exactly the same lane and noise budget.

    Preselect by eligibility of the teacher. Student outcomes never enter selection.
    Within each body cohort both toe angles refer to the same subject and stance.
    """
    rng = np.random.default_rng(seed)
    lookup = {(g, tag, pitch): row for row in pool for g, tag, pitch in [row[:3]]}
    if len(lookup) != len(pool):
        raise ValueError("Repeated training trajectory")
    cells = {k: [] for k in CELLS}
    for style in range(3):
        eligible = {}
        for name in ("rollin", "extended"):
            candidates = sorted(
                tag
                for tag in roster[name]
                if (style, tag, 25.0) in lookup and (style, tag, 26.0) in lookup
            )
            eligible[name] = rng.permutation(candidates).tolist()
        n = min(map(len, eligible.values()))
        if not n:
            raise ValueError("Empty matching stratum")
        for name, tags in eligible.items():
            for angle in (25, 26):
                cells[f"{name}-{angle}"].extend(
                    lookup[style, tag, angle] for tag in tags[:n]
                )
    return cells


def inputs(a, cfg, pop):
    pool, checks = read_batches(a.batches, cfg)
    if a.cell is not None:
        if a.radius != 0.0:
            raise ValueError("Matched cells define the angles")
        used = matched(pool, correction_roster(), a.seed)[a.cell]
    else:
        used = [r for r in pool if abs(r[2] - 25.0) <= a.radius]
    if not used or len(used) * (2 * a.replicas + 1) > a.max_worlds:
        raise ValueError("Empty set or too many simultaneous branches")
    group, tags, angle, raw, x, u = zip(*used, strict=True)
    shapes = [Shape(*map(float, k.split("-")[1:])) for k in tags]
    from motionlab.infra.preparation import prepared

    ordered = list(dict.fromkeys(shapes))
    bank = dict(zip(ordered, prepared(ordered, pop.build, 8), strict=True))
    m = [bank[s] for s in shapes]
    return (
        checks,
        np.array(group),
        list(tags),
        angle,
        m,
        np.stack(raw),
        np.stack(x),
        np.stack(u),
    )


def nominal(a, cfg, m, x, u):
    step = cfg["block"]
    duration = np.diff(np.r_[np.arange(0, cfg["period"], step), cfg["period"]])
    worlds = [initial(b, s[0]) for b, s in zip(m, x, strict=True)]
    history = snapshots(m, worlds, u.transpose(1, 0, 2), duration, a.workers)
    error = float(np.max(np.abs(history[:, :, : x.shape[-1]] - x.transpose(1, 0, 2))))
    if error > 1.0e-8:
        raise ValueError(f"Independent physical replay mismatch {error}")
    return history, duration, error


def muscle_basis(root, cfg):
    arrays = []
    for name, (bank, _) in zip(cfg["banks"], ANCHORS, strict=True):
        path = root / bank / "impulses.npz"
        if sha(path) != name:
            raise ValueError("Basis changed")
        with np.load(path, allow_pickle=False) as f:
            arrays.append(f["Z"])
    return np.stack(arrays)


@torch.no_grad()
def sample(a, run):
    from motionlab.infra.warp import warp_scope

    torch.set_num_threads(1)
    t0 = perf_counter()
    actor, cfg, _ = load(a.policy, a.archive)
    pop = Population(a.archive, a.web, a.cache)
    checks, group, tags, angle, m, raw, x, u = inputs(a, cfg, pop)
    axis = muscle_basis(a.inputs, cfg)
    n, r = len(m), a.replicas
    c = measurements(actor, m, x[:, 0], raw[:, :4])
    if not np.array_equal(actor.gate.predict(torch.tensor(c[:, :4])).numpy(), group):
        raise ValueError("Unexpected training context")
    j, s = features(m[0])
    b = actor.body
    limits = np.stack(
        [neighborhood(one[:, b.indices.numpy()] / b.scale.numpy()) for one in x]
    )
    begin = perf_counter()
    hist, dt, error = nominal(a, cfg, m, x, u)
    ready = perf_counter()
    print("verified", len(m), round(ready - begin, 3), error, flush=True)
    count = n * (1 + 2 * r)
    profile = dict(
        behavior=sha(a.policy),
        matched_cell=a.cell,
        data=checks,
        tags=tags,
        groups=group.tolist(),
        angle=list(angle),
        banks=cfg["banks"],
        command_interval=cfg["block"],
        period=cfg["period"],
        seed=a.seed,
        replicas=r,
        steps=int(count * sum(dt) * 5),
        replay_steps=int(n * sum(dt) * 5),
        reference_error=error,
        load_s=begin - t0,
        replay_s=ready - begin,
    )
    with warp_scope(a.device):
        actor.to(a.device)
        f = Conditional(actor, np.tile(c, (r + 1, 1)), project=StaticProduct)
        world = cuda_world(
            m * (1 + 2 * r), np.tile(x[:, 0], (1 + 2 * r, 1)), a.device, concurrent=True
        )

        def tensor(z, dtype=world.dtype):
            return torch.as_tensor(z, device=a.device, dtype=dtype)

        try:
            rng = torch.Generator(device=a.device).manual_seed(a.seed)
            sigma = tensor(np.geomspace(a.low, a.high, r).repeat(n))
            noise = (
                torch.randn(
                    (len(dt), r * n, m[0].nu),
                    generator=rng,
                    device=a.device,
                    dtype=world.dtype,
                )
                * sigma[None, :, None]
            )

            def act(s, fresh, ids):
                if f.memory is not None:
                    f.memory[n:] = torch.where(
                        fresh[:, None], f.memory[ids], f.memory[n:]
                    )
                return f.advance(s)[0][n:]

            def distance(x):
                return torch.linalg.vector_norm(x[:, b.indices] / b.scale, dim=1)

            stored = tensor(hist)
            control = tensor(u.transpose(1, 0, 2))
            basis = tensor(axis)
            samples = tensor(group, torch.long)
            scale = (tensor(j, torch.long), tensor(s))
            radius = tensor(limits)
            torch.cuda.synchronize()
            start = perf_counter()
            data = collect(
                world,
                stored,
                control,
                dt,
                act,
                basis,
                samples,
                scale,
                radius,
                noise,
                strict_terminal,
                distance,
            )
            torch.cuda.synchronize()
            finished = perf_counter()
            profile.update(
                setup_s=start - ready,
                sample_s=finished - start,
                worlds=count,
                new_transitions=int(data["valid"].sum()),
                invalid_pairs=int(data["invalid"].sum()),
                replay_resets=int(data["fresh"].sum()),
                peak_bytes=torch.cuda.max_memory_allocated(),
                simulation_per_s=profile["steps"] / (finished - start),
            )
            run.arrays(
                "paired.npz",
                **data,
                subject=np.tile(np.arange(n), r),
                sigma=sigma.cpu().numpy(),
            )
        finally:
            world.close()
    profile.update(seconds=perf_counter() - t0, samples=sha(a.out / "paired.npz"))
    run.json("manifest.json", profile)
    print({k: v for k, v in profile.items() if not isinstance(v, list)}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("web", "archive", "inputs", "cache", "policy", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--batches", nargs="+", type=Path, required=True)
    p.add_argument("--replicas", type=int, default=6)
    p.add_argument("--radius", type=float, default=0.0)
    p.add_argument("--cell", choices=CELLS)
    p.add_argument("--low", type=float, default=1.0e-5)
    p.add_argument("--high", type=float, default=1.0e-3)
    p.add_argument("--seed", type=int, default=7201)
    p.add_argument("--workers", type=int, default=18)
    p.add_argument("--max-worlds", type=int, default=1152)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    if not 0 < a.low <= a.high <= 1 or a.replicas < 1 or a.max_worlds < 1:
        p.error("Invalid budget or excitation scales")
    with workdir(a.out, peak=256 * MIB) as run:
        sample(a, run)
