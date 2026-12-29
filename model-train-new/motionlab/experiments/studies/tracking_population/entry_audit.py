"""Score physical entry using the same approved positions, before and after training."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter, sleep

import numpy as np
import torch

from motionlab.experiments.tracking import Library
from motionlab.infra.storage import digest
from motionlab.tasks.squat import limit_scales

from .collect import check, number, rows, save
from .entry import closed, commands, controlled
from .run import INPUTS, REFERENCES
from .stages import frozen


def analyze(policy, lib, root, step):
    results, trials, timeline = [], [], []
    original = json.loads((root / f"eval-{step:06}.json").read_text())["rows"]
    comparison = {(int(r["slot"]), r["activation"]): r for r in original}
    check(len(comparison) == 20, "Ten paired standing cases required")
    for m, ref in zip(lib.models, lib.clips, strict=True):
        slot = int(ref.row["case"]["slot"])
        case = {"step": step, "slot": slot}
        state = ref.standing[-m.na :]
        issued = {}
        for mode in ("zero", "recruit"):
            cmd, row, h = closed(policy, m, ref, mode == "zero")
            issued[mode] = cmd
            prev = comparison[slot, mode]
            check(
                (row["first_limit_ms"], row["strict40"])
                == (prev["first_limit_ms"], prev["strict40"]),
                "Strict standing mismatch",
            )
            if mode == "zero":
                check(
                    row["end_ms"] == 10 * prev["training_ticks"]
                    and abs(row["score_sum"] - prev["training_reward_sum"]) < 2e-5,
                    "Rollout mismatch",
                )
            results.append(
                number(
                    {
                        **case,
                        "initial": mode,
                        "mean_excitation": float(cmd.mean()),
                        "rms_to_screen": float(np.sqrt(np.mean((cmd - state) ** 2))),
                        "rms_to_half": float(np.sqrt(np.mean((cmd - 0.5) ** 2))),
                        "screen_mean": float(state.mean()),
                        **row,
                    }
                )
            )
            for j, (q, margin) in enumerate(
                zip(
                    h.knees[:, 0].flatten(0, 1).numpy(),
                    h.margins[:, 0].flatten().numpy(),
                    strict=True,
                )
            ):
                timeline.append(
                    number(
                        {
                            **case,
                            "initial": mode,
                            "ms": 2 * (j + 1),
                            "right_deg": float(q[0]),
                            "left_deg": float(q[1]),
                            "min_margin_deg": float(margin),
                        }
                    )
                )
        probes = commands(state, issued["zero"], issued["recruit"], 7100 + slot)
        table = list(controlled(m, ref, probes))
        for r in table:
            if r["probe"] == "net_" + r["initial"]:
                old = comparison[slot, r["initial"]]
                check(
                    r["first_limit_ms"] == old["first_limit_ms"]
                    and r["strict40"] == old["strict40"],
                    "Paired clamp mismatch",
                )
                if r["initial"] == "zero":
                    check(
                        abs(r["first_score"] - old["training_first_score"]) < 1e-5,
                        "First reward mismatch",
                    )
        trials.extend({**case, **r} for r in table)
    return results, trials, timeline


def group_trials(trials):
    groups = defaultdict(list)
    for r in trials:
        key = r["probe"]
        if key.startswith("permuted"):
            key = "permuted"
        groups[r["step"], r["initial"], key].append(r)
    for (step, mode, key), group in groups.items():
        values = {
            k: mean(x[k] for x in group)
            for k in (
                "mean_excitation",
                "rms_to_screen",
                "first_score",
                "peak40_deg",
                "mean_knee40",
                "mean_actuator10_nm",
                "min_load40_N",
                "peak40_drop_mm",
            )
        }
        yield number(
            {
                "step": step,
                "initial": mode,
                "probe": key,
                "n": len(group),
                **{
                    k: sum(x[k] for x in group)
                    for k in ("strict40", "strict80", "recovery40")
                },
                **values,
            }
        )


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("steps", type=int, nargs="+")
    p.add_argument("--wait", type=int, default=0)
    opt = p.parse_args()
    torch.set_num_threads(1)
    cfg = json.loads((opt.run / "config.json").read_text())
    args = argparse.Namespace(**cfg["options"])
    check(
        args.control_ms == 40
        and args.reset_activation == "zero"
        and args.training_score == "kinesis"
        and args.training_stop == "markers",
        "Need the unmodified marker-stop experiment",
    )
    check(
        len(set(opt.steps)) == len(opt.steps)
        and all(digest(Path(k)) == v for k, v in INPUTS.items()),
        "Duplicate steps or changed inputs",
    )
    check(not opt.out.exists(), "Use a new output folder")
    args.threads = 2
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), args)
    screened = rows(opt.run / "qualification.csv")
    check(
        all(
            len(
                [
                    r
                    for r in guide
                    if r["phase"] == "standing" and str(r["passed"]) == "True"
                ]
            )
            == 10
            for guide in (screened, lib.log)
        ),
        "Different approved standing conditions",
    )
    scales = {limit_scales(m) for m in lib.models}
    check(len(scales) == 1, "Expected a single diagnostic width and duration")
    opt.out.mkdir(parents=True, exist_ok=False)
    width, steps = scales.pop()
    summary = {"recovery_width_deg": width, "recovery_span_ms": 2 * steps, "runs": []}
    for step in opt.steps:
        net, stamp = frozen(opt.run, step, cfg, opt.wait)
        # The training entry publishes its scalar replay after the checkpoint.
        deadline = perf_counter() + opt.wait
        while not (opt.run / f"eval-{step:06}.json").exists():
            if perf_counter() >= deadline or not (opt.run / ".active").exists():
                raise ValueError(f"Missing independent standing replay for step {step}")
            sleep(0.2)
        if net is None:
            net = lib.fresh(args).eval()
        t = perf_counter()
        results, trials, timeline = analyze(net, lib, opt.run, step)
        tab = {
            "closed": results,
            "held": trials,
            "history": timeline,
            "summary": list(group_trials(trials)),
        }
        files = {}
        for name, data in tab.items():
            fname = f"{name}-{step}.csv"
            save(opt.out, fname, data)
            files[fname] = digest(opt.out / fname)
        record = {
            "step": step,
            "stamp": stamp,
            "elapsed_s": perf_counter() - t,
            "records": files,
            "closed_substeps": len(timeline),
            "probe_substeps": len(trials) * 40,
        }
        summary["runs"].append(record)
        (opt.out / "audit.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(record), flush=True)
        del net


if __name__ == "__main__":
    run()
