"""Independent, persistent CPU recheck of atomic checkpoints.

One-shot: same arguments and CSV schema as family_panels.py.
Stream: native_eval.py WEB development --workers 18 --serve [--cache RESET]
Each line of stdin is a JSON object with name, checkpoint, output. Use
reset=true on the first record of the next comparison group. EOF exits.
"""

import argparse
import csv
import json
import os
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from motionlab.data.cohort import labels
from motionlab.body.anatomy import key
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.evaluation import result
from motionlab.evaluation.panels import check_metadata, panel
from motionlab.models.policies import load_policy
from motionlab.body.resets import load_starts
from motionlab.infra.native_eval_engine import Body, Lane, binding
from motionlab.body.subjects import build


@dataclass(frozen=True)
class Case:
    label: str
    width: int
    body: Body
    initial: np.ndarray
    condition: np.ndarray


def scheduling_costs(path, expected, period):
    """Only row identifier and attempt length are used, never scores or commands."""
    lengths = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            key, n = row["case"], int(row["attempt_ticks"])
            if key in lengths or not 1 <= n <= period:
                raise ValueError("Bad historical lengths")
            lengths[key] = n
    if lengths.keys() != set(expected):
        raise ValueError("Scheduling costs must cover this exact panel")
    return lengths


def plan_groups(jobs, size, workers, costs, balance):
    """Longest first, equal lengths together. Split only short tail jobs.

    Forecast the makespan of a shared worker queue using substeps and neural
    padding. Splitting a tile adds fixed dispatch work, so keep the original
    width unless the projected last worker finishes earlier.
    """
    groups = [jobs[i : i + size] for i in range(0, len(jobs), size)]
    if not (balance and costs and size >= 4 and len(groups) > workers):
        return groups
    import heapq

    def estimate(plan):
        heap = [0] * workers
        for batch in plan:
            lengths = [costs[c.label] for c in batch]
            # Physical work is per lane. Recurrent inference and host
            # dispatch run until the longest lane in this tile retires.
            work = sum(lengths) + (1 + len(batch) / 2) * max(lengths)
            heapq.heapreplace(heap, heap[0] + work)
        return max(heap)

    winner, best = groups, estimate(groups)
    candidate = groups.copy()
    for idx in range(len(groups) - 1, max(-1, len(groups) - workers - 1), -1):
        if len(groups[idx]) < 4:
            continue
        mid = len(groups[idx]) // 2
        candidate[idx : idx + 1] = [groups[idx][:mid], groups[idx][mid:]]
        score = estimate(candidate)
        if score < best:
            best, winner = score, candidate.copy()
    return winner


def prepare(entry, web, cache):
    shape, widths = entry
    m = build(shape)
    body = Body.from_model(m)
    x, c = load_starts(m, web, widths, shape, "cpu", torch.float64, cache)
    return [
        Case(key(w, shape), w, body, row, cond)
        for w, row, cond in zip(widths, x.numpy(), c.numpy(), strict=True)
    ]


def evaluate_trial(case, trial, goal, trained, seconds):
    """Keep official scoring, including all coupled limits and the terminal tail."""
    c = case.condition
    m = case.body.model
    return dict(
        case=case.label,
        mm=case.width,
        trained=int(case.label in trained),
        actual_mm=c[0] * 1000,
        femur_mm=c[1] * 1000,
        tibia_mm=c[2] * 1000,
        lumbar_span_mm=c[3] * 1000,
        mass=m.body_mass.sum(),
        sigma=0.0,
        noise_seed=0,
        feedback=1,
        shared_feedback=0,
        seconds=seconds,
        **result(m, trial, goal),
    )


@torch.inference_mode()
def one(case, model, meta, full_forward):
    """No exploration, no model edits, no shared recurrent state."""
    controller = model.controller(case.condition, feedback=True)
    started = perf_counter()
    lane = Lane(case.body, case.initial, meta["period"], full_forward)
    inference = physics = 0.0
    while not lane.done:
        t = perf_counter()
        command = controller(torch.from_numpy(lane.state)).double().numpy()
        mid = perf_counter()
        lane.advance(command, meta["block"])
        inference += mid - t
        physics += perf_counter() - mid
    trial = lane.trial()
    return [(case, trial, perf_counter() - started)], inference, physics


def publish(output, rows, *, receipt=None):
    """Never expose partial panels or overwrite an existing result."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        csv_path = Path(tmp) / "panel.csv"
        write_csv(csv_path, rows)
        sidecar = output.with_suffix(output.suffix + ".run.json")
        if receipt is not None:
            record = Path(tmp) / "receipt.json"
            store(record, dict(receipt, csv_sha256=sha(csv_path)))
            os.link(record, sidecar)
        try:
            os.link(csv_path, output)
        except BaseException:
            if receipt is not None:
                sidecar.unlink(missing_ok=True)
            raise


class Evaluator:
    """One compiled body per shape, one task per case, new state per trial."""

    def __init__(
        self,
        web,
        cases,
        workers,
        *,
        cache=None,
        full_forward=False,
        batch_size=1,
        compile_rows=False,
    ):
        names = labels(cases)
        if not 0 < workers <= len(names) or len(set(names)) != len(names):
            raise ValueError("Need unique cases and a valid worker count")
        if not 1 <= batch_size <= 32:
            raise ValueError("Choose a CPU inference batch from 1 through 32")
        if compile_rows and batch_size == 1:
            raise ValueError("Compiled rows require a batch of at least 2")
        self.compile_rows = compile_rows
        self.batch_size = batch_size
        self.full_forward = full_forward
        self.signature = None
        self.baseline = {}
        self.names = []
        self.cost = {}
        self.workers = workers
        self.pool = ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="mj-audit"
        )
        try:
            binding()
            groups = self.pool.map(lambda entry: prepare(entry, web, cache), cases)
            self.cases = [case for group in groups for case in group]
            if [case.label for case in self.cases] != names:
                raise ValueError("Lost a case in preparation")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def run(
        self,
        name,
        checkpoint,
        *,
        output=None,
        reset=False,
        history=None,
        balance=False,
        native_group=False,
        pack_rows=False,
    ):
        if not isinstance(name, str) or not name or (not reset and name in self.names):
            raise ValueError("Need a distinct nonempty model name")
        if output is not None and Path(output).exists():
            raise FileExistsError(output)
        start = perf_counter()
        net, meta = load_policy(Path(checkpoint))
        signature = check_metadata(meta)
        if not reset and self.signature is not None and signature != self.signature:
            raise ValueError("Compare matched training histories within a panel")
        net.eval().requires_grad_(False)
        trained = set(signature[0] + signature[1])
        # Earlier lengths affect scheduling only. No trial states are recycled.
        costs = self.cost
        if history is not None:
            if self.names and not reset:
                raise ValueError("Only seed a schedule at group start")
            costs = scheduling_costs(
                history, [c.label for c in self.cases], meta["period"]
            )
        jobs = sorted(self.cases, key=lambda c: -costs.get(c.label, 0))
        t0 = perf_counter()

        batched = net
        pack_fallback = False
        if self.compile_rows:
            from motionlab.evaluation.native_eval_batches import CompiledRows, InferenceMismatch

            try:
                batched = CompiledRows(net, jobs[: self.batch_size], pack=pack_rows)
            except InferenceMismatch:
                if not pack_rows:
                    raise
                pack_fallback = True
                batched = CompiledRows(net, jobs[: self.batch_size])

        def job(group):
            if len(group) == 1:
                trials, nn, phys = one(group[0], net, meta, self.full_forward)
            else:
                from motionlab.evaluation.native_eval_batches import tile

                trials, nn, phys = tile(
                    group, batched, meta, self.full_forward, native_group=native_group
                )
            rows = [
                evaluate_trial(c, trial, meta["goal"], trained, dt)
                for c, trial, dt in trials
            ]
            return rows, nn, phys

        size = self.batch_size
        groups = plan_groups(jobs, size, self.workers, costs, balance)
        parts = list(self.pool.map(job, groups))
        by_case = {r["case"]: r for block, _, _ in parts for r in block}
        if len(by_case) != len(self.cases):
            raise ValueError("Missing or repeated evaluation")
        rows = [by_case[c.label] for c in self.cases]
        base = (
            self.baseline
            if self.baseline and not reset
            else {r["case"]: r["success"] for r in rows}
        )
        for r in rows:
            r.update(policy=name, delta=r["success"] - base[r["case"]])
        t1 = perf_counter()
        if output is not None:
            publish(output, rows)
        self.signature = signature
        self.names = [name] if reset else self.names + [name]
        self.baseline = base
        self.cost = {r["case"]: r["attempt_ticks"] for r in rows}
        work = [
            [(r["attempt_ticks"] + meta["block"] - 1) // meta["block"] for r in block]
            for block, _, _ in parts
        ]
        stats = {
            "event": "done",
            "name": name,
            "output": str(output) if output else None,
            "cases": len(rows),
            "hits": sum(r["success"] for r in rows),
            "ticks": sum(r["attempt_ticks"] for r in rows),
            "batch_size": size,
            "compiled": self.compile_rows,
            "packed": getattr(batched, "packed", False),
            "pack_fallback": pack_fallback,
            "native_group": native_group,
            "balance": balance,
            "scheduled": bool(costs),
            "tiles": len(work),
            "decisions": sum(sum(g) for g in work),
            "padded_decisions": sum(len(g) * max(g) - sum(g) for g in work),
            "worker_controller_s": sum(nn for _, nn, _ in parts),
            "worker_physics_s": sum(phys for _, _, phys in parts),
            "load_s": t0 - start,
            "simulation_and_score_s": t1 - t0,
            "seconds": perf_counter() - start,
        }
        return rows, stats


def emit(**record):
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def serve(engine, seconds):
    emit(
        event="ready", cases=len(engine.cases), workers=engine.workers, seconds=seconds
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if (
                not isinstance(request, dict)
                or not {"name", "checkpoint", "output"} <= request.keys()
                or request.keys()
                - {
                    "name",
                    "checkpoint",
                    "output",
                    "reset",
                    "history",
                    "balance",
                    "native_group",
                    "pack_rows",
                }
                or any(
                    not isinstance(request.get(k, False), bool)
                    for k in ("reset", "balance", "native_group", "pack_rows")
                )
                or ("history" in request and not isinstance(request["history"], str))
                or not all(
                    isinstance(request[k], str) and request[k]
                    for k in ("name", "checkpoint", "output")
                )
            ):
                raise ValueError(
                    "Expected name, checkpoint, output, and optional bool reset"
                )
            _, stats = engine.run(**request)
            emit(**stats)
        except Exception as exc:  # noqa: BLE001 - send the original failure across the pipe, then exit.
            emit(event="error", message=f"{type(exc).__name__}: {exc}")
            return 1
    return 0


def fast_panel(
    web, weights, split, out, workers, *, cache=None, history=None, batch_size=7
):
    """Evaluate independent PPO checkpoints without the benchmark's frozen workload."""
    if (
        out.exists()
        or out.with_suffix(out.suffix + ".run.json").exists()
        or not weights
        or len({name for name, _ in weights}) != len(weights)
    ):
        raise ValueError("Provide distinct models and a new result file")
    start = perf_counter()
    receipt = {
        "split": split,
        "workers": workers,
        "batch_size": batch_size,
        "history_sha256": sha(Path(history)) if history else None,
        "torch": str(torch.__version__),
        "checks": [],
    }
    torch.set_num_threads(1)
    with Evaluator(
        web,
        panel(split),
        workers,
        cache=cache,
        batch_size=batch_size,
        compile_rows=True,
    ) as engine:
        batches = []
        for name, checkpoint in weights:
            weight_id = sha(Path(checkpoint))
            rows, stats = engine.run(
                name,
                checkpoint,
                native_group=True,
                pack_rows=True,
                balance=True,
                history=history if not batches else None,
            )
            receipt["checks"].append(dict(stats, policy_sha256=weight_id))
            batches.append(rows)
            print(
                "completed",
                name,
                stats["cases"],
                stats["hits"],
                stats["seconds"],
                flush=True,
            )
        receipt["through_evaluation_s"] = perf_counter() - start
        publish(
            out,
            [row for group in zip(*batches, strict=True) for row in group],
            receipt=receipt,
        )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("web", type=Path)
    cli.add_argument(
        "split", choices=("axes", "other", "transfer", "development", "inner")
    )
    cli.add_argument("out", type=Path, nargs="?")
    cli.add_argument("--workers", default=4, type=int)
    cli.add_argument("--cache", type=Path)
    cli.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Experimental CPU row tiling, qualify numerically before use",
    )
    cli.add_argument("--model", nargs=2, action="append")
    cli.add_argument(
        "--compile-rows",
        action="store_true",
        help="Trace row products with full precision, experimental",
    )
    cli.add_argument("--serve", action="store_true")
    cli.add_argument(
        "--full-forward",
        action="store_true",
        help="Retain the redundant full mj_forward for numerical comparison",
    )
    args = cli.parse_args(argv)
    if args.serve:
        import faulthandler

        if not faulthandler.is_enabled():
            faulthandler.enable()
        if args.model or args.out:
            cli.error("Stream mode reads checkpoints and output names from stdin")
    elif not args.model or not args.out or args.out.exists():
        cli.error("Specify --model and a new output CSV")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    first = perf_counter()
    with Evaluator(
        args.web,
        panel(args.split),
        args.workers,
        cache=args.cache,
        full_forward=args.full_forward,
        batch_size=args.batch_size,
        compile_rows=args.compile_rows,
    ) as engine:
        setup = perf_counter() - first
        if args.serve:
            return serve(engine, setup)
        batches = []
        print("ready", len(engine.cases), setup, flush=True)
        for name, checkpoint in args.model:
            rows, stats = engine.run(name, checkpoint)
            batches.append(rows)
            print(
                "completed",
                name,
                len(rows),
                stats["hits"],
                perf_counter() - first,
                flush=True,
            )
        publish(args.out, [r for group in zip(*batches, strict=True) for r in group])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
