"""Study 83. Paired dense-expert ablations on the original ten trajectories."""

import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.experiments.cli import main
from motionlab.experiments.tracking import Library
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest

from .collect import check, rows, save
from .credit_diagnostics import decompose, reset_inputs, response
from .entry_noise import noisy
from .paired import dense_options
from .run import INPUTS, REFERENCES, close
from .stages import frozen, one


CHANGES = {
    "prefix": ("--training-stop", "prefix"),
    "progress": ("--training-score", "progress"),
    "gamma": ("--expert-gamma", "0.90"),
    "recruit": ("--reset-activation", "recruit"),
    "shared": ("--expert-shared", "0.50"),
    "rms": ("--expert-rms", "0.20"),
    "guard": ("--expert-kl", "0.03"),
    "mirror": ("--mirror-weight", "0.10"),
}
ARMS = [
    "base",
    "full",
    *("without-" + k for k in CHANGES),
    "fixed",
    "continuous",
    "onset",
    "combined",
]


def options(arm, seed, updates):
    flags = dense_options()
    if arm not in ARMS:
        raise ValueError("Unknown ablation")
    flags[flags.index("--seed") + 1] = str(seed)
    flags[flags.index("--updates") + 1] = str(updates)
    for name, (option, value) in CHANGES.items():
        if arm in ("base", "without-" + name):
            continue
        if option in flags:
            flags[flags.index(option) + 1] = value
        else:
            flags.extend([option, value])
    if arm in ("fixed", "combined"):
        flags.append("--fixed-exploration-basis")
    if arm in ("continuous", "combined"):
        flags[flags.index("--training-score") + 1] = "continuous"
    if arm in ("onset", "combined"):
        flags.append("--onset-severity")
    return flags


def certify(out, step, *, initial_reference=False):
    config = json.loads((out / "config.json").read_text())
    torch.set_num_threads(1)
    if step > 1:
        decompose(out, step)
    policy, stamp = frozen(out, step, config)
    args = argparse.Namespace(**config["options"])
    args.threads = 1
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), args)
    expected = [
        (int(r["slot"]), int(r["step"]))
        for r in rows(out / "qualification.csv")
        if r["passed"] == "True"
    ]
    check(
        expected == [(lib.rows[s.clip]["case"]["slot"], s.step) for s in lib.starts]
        and len(expected) == 1007,
        "Changed starting panel",
    )
    inputs = reset_inputs(lib)
    if initial_reference:
        response(lib.fresh(args).eval(), inputs, out, 0)
    response(policy, inputs, out, step)
    results = []
    for zero, name in ((True, "zero"), (False, "recruit")):
        start = perf_counter()
        measured = []
        for model in lib.unique:
            world = NativeWorld(model, 1, 1, trace_limits=True)
            try:
                reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
                for s in lib.starts:
                    if lib.models[s.clip] is model:
                        measured.append(one(policy, lib, reader, s, step, zero=zero))
            finally:
                world.close()
        measured.sort(key=lambda r: (r["slot"], r["frame"]))
        check(
            [(r["slot"], r["frame"]) for r in measured] == sorted(expected),
            "Incomplete phase panel",
        )
        fixed = [
            r
            for m, ref in zip(lib.models, lib.clips, strict=True)
            for r in noisy(policy, m, ref, step, zero=zero)
        ]
        check(len(fixed) == 640, "Missing fixed draws")
        save(out, f"phase-{step}-{name}.csv", measured)
        save(out, f"draws-{step}-{name}.csv", fixed)
        standing = [r for r in measured if not r["frame"]]
        mid = [r for r in measured if r["frame"]]
        result = dict(
            checkpoint=stamp,
            activation=name,
            step=step,
            elapsed_s=perf_counter() - start,
            phase_steps=sum(r["ticks"] * 5 for r in measured),
            noisy_steps=len(fixed) * 40 + 20 * len(fixed) // 32,
            noise40=sum(r["strict40"] for r in fixed),
            noise80=sum(r["strict80"] for r in fixed),
        )
        for label, group in (("stand", standing), ("mid", mid)):
            for ms in (40, 80, 160, 400):
                result[f"{label}{ms}"] = sum(
                    r["strict_ticks"] * 10 >= ms for r in group
                )
        print(json.dumps(result), flush=True)
        results.append(result)
    return results


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--keep-open",
        action="store_true",
        help="Await paired comparison before closing",
    )
    p.add_argument(
        "--finalize", action="store_true", help="Close an already certified run"
    )
    op = p.parse_args()
    start = perf_counter()
    out = op.out
    check(
        out and all(digest(Path(path)) == stamp for path, stamp in INPUTS.items()),
        "Pilot library or donor differs",
    )
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    flags = options(op.arm, op.seed, op.updates)
    if not op.finalize:
        check(
            not main(
                [
                    "track",
                    REFERENCES,
                    str(out),
                    *flags,
                    *(["--resume"] if op.resume else []),
                ]
            ),
            "Training failed",
        )
        trained = perf_counter()
        panels = certify(out, op.updates, initial_reference=op.arm == "base")
        record = dict(
            arm=op.arm,
            flags=flags,
            revision=revision,
            training_s=trained - start,
            total_s=perf_counter() - start,
            panels=panels,
        )
        with (out / f"credit-{op.updates}.json").open("x") as stream:
            json.dump(record, stream, indent=2)
    report = json.loads((out / f"credit-{op.updates}.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    check(
        report["flags"] == flags
        and len(report["panels"]) == 2
        and all(r["checkpoint"] == summary["policy"] for r in report["panels"]),
        "Certification mismatch",
    )
    check(
        summary["physical_substeps"] == op.updates * 2048 * 20,
        "Physical budget mismatch",
    )
    if not op.keep_open:
        from .credit_report import collect

        # Independent tables, accounting and final checkpoint are verified
        # before this run becomes eligible for retirement.
        collect(out, op.updates)
        close(
            out,
            report["revision"],
            expected_updates=op.updates,
            command=f"python -m {__spec__.name} {op.arm} --updates {op.updates} --seed {op.seed} --out <new-run>",
        )


if __name__ == "__main__":
    run()
