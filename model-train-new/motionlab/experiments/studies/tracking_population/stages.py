"""Evaluate a frozen policy at every approved reset, independently of the sampler."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.decision_trace import describe
from motionlab.evaluation.phase_starts import first_limits
from motionlab.experiments.tracking import Library, restore_policy
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.infra.storage import digest
from motionlab.tasks.tracking import PHASES, Targets
from motionlab.tasks.tracking_rules import TrackingRules
from motionlab.training.tracking_rollout import rollout

from .run import INPUTS, REFERENCES


def frozen(run, step, config, timeout=0):
    if not step:
        return None, "seed-" + str(config["options"]["seed"])
    until = perf_counter() + timeout
    while True:
        # The run publishes the verified ledger atomically. Read one snapshot
        # into RAM before rotation, without delaying cleanup or pinning a file.
        ledger = run / "rolling.json"
        saved = json.loads(ledger.read_text())["saved"] if ledger.exists() else []
        entry = next((item for item in saved if item["step"] == step), None)
        if entry is not None:
            break
        if (
            (saved and saved[-1]["step"] > step)
            or perf_counter() >= until
            or not (run / ".active").exists()
        ):
            raise FileNotFoundError(f"No live snapshot for step {step}")
        sleep(0.25)
    path = run / entry["name"]
    if not path.exists() and (run / "policy.pt").exists():
        path = run / "policy.pt"
    with path.open("rb") as stream:
        payload = stream.read()
    if hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError("Checkpoint does not match the committed ledger")
    blob = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if blob["config"] != config or blob["step"] != step:
        raise ValueError("Unexpected experiment")
    print(f"verified {step} {entry['sha256']}", flush=True)
    return restore_policy(blob["policy"]).eval(), entry["sha256"]


@torch.no_grad()
def one(policy, lib, reader, s, step, *, zero=True):
    m = reader.world.m
    ref = lib.clips[s.clip]
    weight = torch.tensor(
        [-m.opt.gravity[2] * m.body_subtreemass[1]], dtype=torch.float64
    )
    plan = Targets(reader.world, lib.clips, [s], ref.steps - s.step, subframes=True)
    ep = rollout(policy, reader, plan, weight, rules=TrackingRules(zero=zero))
    row = describe(ep, [s], lib.clips, step)[0]
    if row["truncated"]:
        raise ValueError("Unexpected budget truncation during full replay")
    ids = reader.world.idx
    lo, hi = m.jnt_range[ids].T
    q = reader.world.joint_trace[0].numpy()
    margin = np.rad2deg(np.minimum(q - lo, hi - q))
    row.update(first_limits(m, ids, margin, (row["ticks"] - 1) * 10))
    last = ep.metrics[row["ticks"] - 1, 0]
    if (row["first_limit_ms"] is not None) != bool(last[8] < 0):
        raise ValueError("Inconsistent final limit trace")
    row["cause"] = (
        "limit"
        if row["first_limit_ms"] is not None
        else "support"
        if last[10] <= 0
        else "contact"
        if last[11] >= 1
        else "balance"
        if row["failed"]
        else "end"
    )
    return row


def run(argv=None, *, on_policy=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("steps", type=int, nargs="+")
    parser.add_argument(
        "--wait",
        type=int,
        default=0,
        help="Wait at most this many seconds for each rolling snapshot",
    )
    opt = parser.parse_args(argv)
    torch.set_num_threads(1)
    start = perf_counter()
    config = json.loads((opt.run / "config.json").read_text())

    # Read already available rolling generations before rebuilding the
    # reference set. For a future generation, prepare that set during training.
    def snapshots():
        return {i: frozen(opt.run, i, config, opt.wait) for i in opt.steps}

    policies = None if opt.wait else snapshots()
    if any(digest(Path(p)) != h for p, h in INPUTS.items()):
        raise ValueError("Pilot data changed")
    args = argparse.Namespace(**config["options"])
    if args.reset_activation != "zero" or not args.goal or args.control_ms != 40:
        raise ValueError("Use this comparison only for the zero-reset pilot")
    args.threads = 1
    lib = Library(Path(REFERENCES), Path("runs/experiments/65/donor/knee.npz"), args)
    with (opt.run / "qualification.csv").open() as f:
        approved = [
            (r["slot"], r["phase"], r["step"])
            for r in csv.DictReader(f)
            if r["passed"] == "True"
        ]
    if approved != [
        (str(lib.rows[s.clip]["case"]["slot"]), PHASES[s.phase], str(s.step))
        for s in lib.starts
    ]:
        raise ValueError("Reference start list mismatch")
    opt.out.mkdir(exist_ok=True, parents=True)
    print("approved", len(approved), perf_counter() - start, flush=True)
    if policies is None:
        policies = snapshots()
    for step, (policy, checksum) in policies.items():
        t0 = perf_counter()
        if not step:
            policy = lib.fresh(args).eval()
        if on_policy is not None:
            on_policy(lib, policy, step)
        rows = []
        for m in lib.unique:
            world = NativeWorld(m, 1, 1, trace_limits=True)
            try:
                reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
                for s in lib.starts:
                    if lib.models[s.clip] is m:
                        rows.append(one(policy, lib, reader, s, step))
            finally:
                world.close()
            print("evaluated", step, len(rows), perf_counter() - t0, flush=True)
        rows.sort(key=lambda r: (r["slot"], r["frame"]))
        if len(rows) != len(approved):
            raise ValueError("Missing starts")
        path = opt.out / f"strict-{step:02}.csv"
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        meta = {
            "step": step,
            "checkpoint": checksum,
            "table": digest(path),
            "elapsed_s": perf_counter() - t0,
            "cases": len(rows),
            "strict40": sum(r["strict_ticks"] >= 4 for r in rows),
            "strict80": sum(r["strict_ticks"] >= 8 for r in rows),
            "causes": Counter(r["cause"] for r in rows),
            "physical_steps": 5 * sum(r["ticks"] for r in rows),
        }
        with path.with_suffix(".json").open("x") as f:
            json.dump(meta, f)
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    run()
