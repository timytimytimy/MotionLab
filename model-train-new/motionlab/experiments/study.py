"""Three independently ablatable training losses for recurrent muscle PPO.

Only training receives a trajectory score. The saved actor and safety gates
are the same as for the plain 354-channel policy.
"""

import argparse
import time
from pathlib import Path

import torch

from motionlab.data.cohort import labels, training
from motionlab.experiments.runner import run
from motionlab.experiments.settings import PHASE
from motionlab.experiments.runtime import (
    backend_options,
    fast_argument,
    geometric_exclusions,
    shared_setup,
    worlds,
)
from motionlab.models.policies import load_policy
from motionlab.training.objective import ARMS, Objective


def study(args):
    """Reuse a physical world across matched arms, reset the networks and RNG."""
    backend = backend_options(args)
    torch.set_num_threads(1)
    _, meta = load_policy(args.student)
    if len(set(args.arms)) != len(args.arms) or (args.resume and len(args.arms) != 1):
        raise ValueError("Use unique arms and one arm per resume")
    selected = geometric_exclusions(args.geometry, PHASE["count"])
    plan = training(meta["conditions"], PHASE["count"], excluded=selected)
    ids = labels(plan)
    first = time.monotonic()
    names = [args.output.parent / (args.output.name + "-" + arm) for arm in args.arms]
    if any(p.exists() for p in names):
        raise FileExistsError("Use an unused prefix")
    layout = (plan, args.web, args.cache, args.device, PHASE["threads"], args.pairs)
    with worlds(*layout, **backend) as shared:
        reuse = shared_setup(shared, *layout, **backend)
        print(
            "physical setup", len(plan), len(ids), time.monotonic() - first, flush=True
        )
        for arm, out in zip(args.arms, names, strict=True):
            opt = argparse.Namespace(
                task="train",
                student=args.student,
                web=args.web,
                out=out,
                count=PHASE["count"],
                geometry=args.geometry,
                pairs=args.pairs,
                updates=args.updates,
                seed=args.seed,
                epochs=PHASE["epochs"],
                threads=PHASE["threads"],
                lr=PHASE["lr"],
                layerwise=True,
                sigma=PHASE["sigma"],
                max_kl=PHASE["max_kl"],
                error=PHASE["error"],
                device=args.device,
                relative=False,
                recenter=False,
                context_only=False,
                recover_limits=False,
                tile_pairs=None,
                slots=None,
                **backend,
                cache=args.cache,
                save_every=PHASE["save_every"],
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
    p.add_argument("--updates", type=int, default=PHASE["updates"])
    p.add_argument("--seed", type=int, default=PHASE["seed"])
    p.add_argument("--pairs", type=int, default=PHASE["pairs"])
    p.add_argument("--device", default=PHASE["device"])
    fast_argument(p)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--arms", nargs="+", choices=ARMS, default=PHASE["arms"]
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    study(p.parse_args(argv))
