"""Three independently ablatable training losses for recurrent muscle PPO.

Only training receives a trajectory score. The saved actor and safety gates
are the same as for the plain 354-channel policy.
"""

import argparse
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from family_cohort import labels, training
from motionlab.experiments.runner import run
from motionlab.experiments.runtime import backend_options, geometric_exclusions, worlds
from motionlab.policies import load_policy
from motionlab.training.objective import ARMS, Objective


def study(args):
    """Reuse a physical world across matched arms, reset the networks and RNG."""
    backend = backend_options(args)
    torch.set_num_threads(1)
    _, meta = load_policy(args.student)
    if len(set(args.arms)) != len(args.arms) or (args.resume and len(args.arms) != 1):
        raise ValueError("Use unique arms and one arm per resume")
    selected = geometric_exclusions(args.geometry, 512)
    plan = training(meta["conditions"], 512, excluded=selected)
    ids = labels(plan)
    first = time.monotonic()
    names = [args.output.parent / (args.output.name + "-" + arm) for arm in args.arms]
    if any(p.exists() for p in names):
        raise FileExistsError("Use an unused prefix")
    with worlds(
        plan, args.web, args.cache, args.device, 6, args.pairs, **backend
    ) as shared:

        def reuse(cases, web, cache, device, threads, pairs, **options):
            if (
                labels(cases) != ids
                or (web, cache, device, threads, pairs)
                != (args.web, args.cache, args.device, 6, args.pairs)
                or options
                != dict(backend, trace_limits=False, tile_pairs=None, slots=None)
            ):
                raise ValueError("Shared physical layout changed")
            return nullcontext(shared)

        print(
            "physical setup", len(plan), len(ids), time.monotonic() - first, flush=True
        )
        for arm, out in zip(args.arms, names, strict=True):
            opt = argparse.Namespace(
                task="train",
                student=args.student,
                web=args.web,
                out=out,
                count=512,
                geometry=args.geometry,
                pairs=args.pairs,
                updates=args.updates,
                seed=args.seed,
                epochs=2,
                threads=6,
                lr=1e-6,
                layerwise=True,
                sigma=0.0006,
                max_kl=0.025,
                error=0.0,
                device=args.device,
                relative=False,
                recenter=False,
                context_only=False,
                recover_limits=False,
                tile_pairs=None,
                slots=None,
                **backend,
                cache=args.cache,
                save_every=4,
                optimizer=True,
                resume=args.resume,
                warm=None,
                keep=[j for j in (4, 8) if j < args.updates],
            )
            objective = Objective(
                arm, args.student, args.certificates, ids, shared[0].device
            )
            print("starting", arm, time.strftime("%H:%M:%S"), flush=True)
            run(opt, setup=reuse, objective=objective)
            del objective


def arguments(p):
    p.add_argument("student", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("certificates", type=Path)
    p.add_argument("--web", type=Path, default=Path("web"))
    p.add_argument("--cache", type=Path, default=Path("reset"))
    p.add_argument("--geometry", type=Path, default=Path("geometric-only.csv"))
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--fast-physics",
        action="store_true",
        help="Use the verified compact CUDA schedule",
    )
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--arms", nargs="+", choices=ARMS, default=["full", "raw", "terminal", "free"]
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    study(p.parse_args(argv))
