"""Time a frozen PPO workload all the way to independently audited CSV files.

The native service runs in its own CPU process. Only atomically published files
cross the boundary. No model is selected or promoted by this benchmark.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from threading import Thread
from time import perf_counter

import torch

from family_cohort import digest, labels, training
from motionlab.artifacts import sha, store, write_csv
from motionlab.experiments.runner import run
from motionlab.experiments.runtime import geometric_exclusions, worlds
from motionlab.models import MusclePolicy
from motionlab.panels import panel
from motionlab.policies import load_policy
from motionlab.tasks import squat
from motionlab.training.objective import Objective
from motionlab.training.sampling import collect as collect_batch

collect = partial(collect_batch, task=squat)


def verified_rows(file, name, expected):
    with file.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected) or {r["case"] for r in rows} != expected:
        raise ValueError("Missing or duplicated native evaluation")
    for row in rows:
        if (
            row["policy"] != name
            or int(row["noise_seed"])
            or float(row["sigma"])
            or not int(row["feedback"])
            or int(row["period_ticks"]) != 461
            or int(row["success"])
            and int(row["uninterrupted_ticks"]) != 461
        ):
            raise ValueError("Wrong evaluation task, checkpoint or incomplete success")
    return rows


class AuditStream:
    """A nonblocking, ordered handoff. Timings include queuing and publication."""

    def __init__(self, proc, out, times, expected):
        self.proc, self.out, self.times, self.expected = proc, out, times, expected
        self.sent, self.receipts, self.errors = [], [], []
        self.reader = Thread(target=self.receive, daemon=True)
        self.reader.start()

    def receive(self):
        try:
            for line in self.proc.stdout:
                event = json.loads(line)
                if event.get("event") != "done":
                    raise RuntimeError(f"Native service rejected request: {event}")
                event["arrived_s"] = perf_counter() - self.zero
                self.receipts.append(event)
                print("result", event, flush=True)
        except (OSError, ValueError, RuntimeError, AttributeError) as exc:
            self.errors.append(exc)

    def begin(self):
        self.zero = perf_counter()

    def send(self, step, path):
        if self.errors:
            raise self.errors[0]
        if step != self.times[len(self.sent)] or not path.is_file():
            raise ValueError("Unexpected checkpoint order or missing file")
        name = f"full-{step}"
        item = {
            "name": name,
            "checkpoint": str(path),
            "output": str(self.out / (name + ".csv")),
        }
        self.proc.stdin.write(json.dumps(item) + "\n")
        self.proc.stdin.flush()
        item["published_s"] = perf_counter() - self.zero
        self.sent.append(item)
        print("dispatch", item, flush=True)

    def finish(self):
        if len(self.sent) != len(self.times):
            raise RuntimeError("Missing checkpoint")
        self.proc.stdin.close()
        self.reader.join(timeout=900)
        if self.reader.is_alive():
            raise TimeoutError("Native audit took too long")
        if self.errors:
            raise self.errors[0]
        if self.proc.wait(timeout=20) != 0:
            raise RuntimeError("Native service did not exit cleanly")
        data = []
        for job, event in zip(self.sent, self.receipts, strict=True):
            if (
                event["name"] != job["name"]
                or event["output"] != job["output"]
                or event["cases"] != len(self.expected)
            ):
                raise RuntimeError("Wrong native response")
            rows = verified_rows(Path(job["output"]), job["name"], self.expected)
            if sum(int(r["success"]) for r in rows) != event["hits"]:
                raise RuntimeError("Incomplete result file")
            data.extend(rows)
        write_csv(self.out / "evaluation.csv", data)
        return len(data)


@contextmanager
def service(args, times):
    cmd = [
        sys.executable,
        "-u",
        str(args.native),
        str(args.web),
        "development",
        "--workers",
        str(args.workers),
        "--cache",
        str(args.cache),
        "--serve",
    ]
    if args.batch_size != 1:
        cmd.extend(("--batch-size", str(args.batch_size)))
    if args.compile_rows:
        cmd.append("--compile-rows")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
    )
    expected = set(labels(panel("development")))
    with (args.out / "native.log").open("x") as log:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            text=True,
            bufsize=1,
        )
        try:
            ready = json.loads(proc.stdout.readline())
            if ready.get("event") != "ready" or ready["cases"] != len(expected):
                raise ValueError("Unexpected native panel")
            print("native", ready, flush=True)
            yield AuditStream(proc, args.out, times, expected), ready
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            proc.stdin.close()
            proc.stdout.close()


def workload(args):
    cfg = json.loads((args.reference / "config.json").read_text())
    required = {
        "count": 512,
        "pairs": 256,
        "updates": 16,
        "epochs": 2,
        "seed": 7,
        "student": sha(args.student),
        "geometry_sha256": sha(args.geometry),
        "cohort": digest(),
        "period": 461,
        "block": 4,
        "mujoco": "3.16.0",
        "sigma": 0.0006,
        "error": 0.0,
        "layerwise": True,
        "lr": 1e-6,
        "max_kl": 0.025,
        "keep": [4, 8],
        "start_update": 0,
        "recover_limits": False,
        "relative": False,
        "recenter": False,
        "context_only": False,
        "optimizer": True,
        "save_every": 4,
        "goal": 400.0,
    }
    if (
        any(cfg.get(k) != v for k, v in required.items())
        or cfg["objective"]["arm"] != "full"
    ):
        raise ValueError("Expected frozen full reference and geometry")
    opts = {
        k: cfg[k]
        for k in (
            "count",
            "pairs",
            "updates",
            "epochs",
            "seed",
            "threads",
            "device",
            "lr",
            "sigma",
            "max_kl",
            "layerwise",
            "relative",
            "recenter",
            "context_only",
            "recover_limits",
            "error",
            "optimizer",
            "save_every",
            "keep",
        )
    }
    return argparse.Namespace(
        **opts,
        task="train",
        student=args.student,
        cache=args.cache,
        geometry=args.geometry,
        web=args.web,
        out=args.out / "fit",
        resume=None,
        warm=None,
        compact=args.compact,
        slots=None,
        tile_pairs=None,
        dynamics_only=args.dynamics_only,
        fused_mass=args.fused_mass,
        parallel_paths=args.parallel_paths,
    ), cfg


def main(args):
    torch.set_num_threads(1)
    task, cfg = workload(args)
    actor, meta = load_policy(task.student)
    cases = training(
        meta["conditions"],
        task.count,
        excluded=geometric_exclusions(task.geometry, task.count),
    )
    ids = labels(cases)
    if ids != cfg["cases"] or len(ids) != 509 or len(cases) != 65:
        raise ValueError("Changed training conditions")
    args.out.mkdir(parents=True, exist_ok=False)
    times = [*task.keep, task.updates]
    start = perf_counter()
    options = {
        "compact": task.compact,
        "dynamics_only": task.dynamics_only,
        "fused_mass": task.fused_mass,
        "parallel_paths": task.parallel_paths,
    }
    with (
        service(args, times) as (audit, ready),
        worlds(
            cases,
            task.web,
            task.cache,
            task.device,
            task.threads,
            task.pairs,
            **options,
        ) as shared,
    ):
        env, states, context, schedule = shared
        # Warm both major body cohorts on a disposable copy. Never advance the
        # stream or the weights used in the timed run.
        model = MusclePolicy(actor).to(env.device)
        probe = torch.Generator(device=env.device).manual_seed(task.seed + 97)
        for index in schedule[:2]:
            collect(env, model, meta, states[index], context[index], task.sigma, probe)
        del model, actor
        torch.cuda.synchronize(env.device)
        objective = Objective("full", task.student, args.certificates, ids, env.device)
        if objective.spec != cfg["objective"]:
            raise ValueError("Objective, protected panel or coefficients changed")

        def reuse(cohort, web, cache, device, threads, pairs, **kw):
            if (
                labels(cohort) != ids
                or pairs != task.pairs
                or device != task.device
                or any(kw[k] != v for k, v in options.items())
                or kw["trace_limits"]
                or kw["slots"]
            ):
                raise ValueError("Mismatched physical layout")
            return nullcontext(shared)

        torch.cuda.synchronize(env.device)
        cold = perf_counter() - start
        print("prepared", cold, flush=True)
        audit.begin()
        run(task, setup=reuse, objective=objective, on_checkpoint=audit.send)
        torch.cuda.synchronize(env.device)
        train_s = perf_counter() - audit.zero
        count = audit.finish()
        total_s = perf_counter() - audit.zero
    rows = [
        json.loads(line) for line in (task.out / "curve.jsonl").read_text().splitlines()
    ]
    ref = [
        json.loads(line)
        for line in (args.reference / "curve.jsonl").read_text().splitlines()
    ]
    summary = json.loads((task.out / "summary.json").read_text())
    if (
        len(rows) != 16
        or summary["episodes"] != 8192
        or count != 1584
        or any(
            a["condition_ids"] != b["condition_ids"]
            for a, b in zip(rows, ref, strict=True)
        )
    ):
        raise ValueError("Budget mismatch")
    report = {
        "cold_s": cold,
        "native_ready": ready,
        "options": options,
        "submissions": audit.sent,
        "receipts": audit.receipts,
        "train_s": train_s,
        "wall_s": total_s,
        "last_file_s": audit.receipts[-1]["arrived_s"],
        "native_cases": count,
        "reference": sha(args.reference / "config.json"),
        "native_source": sha(args.native),
        "native_settings": {
            "workers": args.workers,
            "batch_size": args.batch_size,
            "compile_rows": args.compile_rows,
        },
        "summary": summary,
    }
    store(args.out / "timing.json", report)
    print("end_to_end", total_s, "training", train_s, "native", count, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--compile-rows", action="store_true")
    for name, value in (
        ("reference", "exp/53-full"),
        ("certificates", "analysis53/baseline256.csv"),
        ("student", "student.pt"),
        ("cache", "reset"),
        ("web", "web"),
        ("geometry", "geometric-only.csv"),
    ):
        parser.add_argument("--" + name, type=Path, default=Path(value))
    for name in ("compact", "dynamics-only", "fused-mass", "parallel-paths"):
        parser.add_argument("--" + name, action="store_true")
    main(parser.parse_args())
