"""Use train.py's standard train command for every arm; only inject experiment options."""

import argparse
import time
from pathlib import Path

import torch

from motionlab.data.cohort import labels
from motionlab.experiments.runtime import shared_setup
from train import main as train

from .control import Control
from .coverage import prepared, roster
from .noise import Innovations
from .protocol import SIGMA, dispatch, inputs, modes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument(
        "arms",
        nargs="+",
        choices=[
            "focus",
            "unguarded",
            "mix",
            "pair_return",
            "zero",
            "value",
            "value_mix",
            "forecast",
            "smooth",
            "synergy",
        ],
    )
    p.add_argument("--coverage", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--updates", type=int, default=16)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--tapes", type=Path, default=Path("../squat53"))
    p.add_argument("--deadline", type=float, required=True)
    args = p.parse_args()
    if not args.prefix.replace("-", "").isalnum() or len(set(args.arms)) != len(
        args.arms
    ):
        raise ValueError("Use a fresh prefix and unique arms")
    torch.set_num_threads(1)
    _, meta, cases, kept = inputs()
    if args.coverage:
        _, cases = roster(meta, kept)
    settings = dispatch(args.device, args.pairs)
    layout = (cases, Path("web"), Path("reset"), args.device, 6, args.pairs)
    with prepared(meta, kept, layout, settings, args.coverage) as shared:
        reuse = shared_setup(shared, *layout, **settings)
        for arm in args.arms:
            if time.time() + 150 > args.deadline:
                raise TimeoutError("Insufficient budget for next arm")
            out = Path("exp") / (args.prefix + "-" + arm.replace("_", "-"))
            if out.exists():
                raise FileExistsError(out)
            device = shared[0].device
            noise = None
            estimator = None
            if arm in ("smooth", "synergy"):
                basis = (
                    modes(args.tapes, meta)[0].to(device) if arm == "synergy" else None
                )
                noise = Innovations(160, basis)
            if arm not in ("focus", "mix", "smooth", "synergy", "unguarded"):
                from .critic import Estimator

                estimator = Estimator(arm, device, args.seed)
            signal = Control(
                meta,
                cases,
                device,
                out,
                focus=arm not in ("mix", "value_mix"),
                estimator=estimator,
                noise=noise,
                guarded=arm != "unguarded",
                coverage=args.coverage,
            )
            opts = [
                "train",
                "student.pt",
                "web",
                str(out),
                "--cache",
                "reset",
                "--count",
                "256",
                "--device",
                args.device,
                "--pairs",
                str(args.pairs),
                "--updates",
                str(args.updates),
                "--seed",
                str(args.seed),
                "--epochs",
                "2",
                "--layerwise",
                "--lr",
                "1e-6",
                "--max-kl",
                "0.025",
                "--threads",
                "6",
                "--error",
                "0",
                "--sigma",
                str(SIGMA),
                "--optimizer",
                "--save-every",
                str(args.updates),
                "--keep",
                *[str(n) for n in (4, 8) if n < args.updates],
            ]
            if args.resume:
                if len(args.arms) != 1:
                    raise ValueError("Resume one matching arm at a time")
                opts.extend(["--resume", str(args.resume)])
            print("launch", arm, opts, flush=True)
            train(
                opts,
                training_options={
                    "subset": labels(cases),
                    "objective": signal,
                    "setup": reuse,
                },
            )
            del signal, estimator


if __name__ == "__main__":
    main()
