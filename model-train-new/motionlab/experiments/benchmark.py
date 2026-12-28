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
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from threading import Thread
from time import perf_counter

from motionlab.data.cohort import digest, labels, training
from motionlab.data.artifacts import sha, store, write_csv
from motionlab.experiments.runner import run
from motionlab.experiments.settings import ROOT
from motionlab.experiments.runtime import WARP_OPTIONS, geometric_exclusions, worlds
from motionlab.models import MusclePolicy
from motionlab.evaluation.panels import panel
from motionlab.models.policies import load_policy
from motionlab.tasks import squat
from motionlab.training.objective import Objective
from motionlab.training.sampling import collect as collect_batch

collect = partial(collect_batch, task=squat)
NATIVE_SERVICE = ROOT / "motionlab" / "evaluation" / "native_eval.py"

# Helpers shared by the legacy one-group and consecutive frozen workloads.
__all__ = [
    "AuditStream",
    "MusclePolicy",
    "Objective",
    "collect",
    "geometric_exclusions",
    "labels",
    "load_policy",
    "run",
    "service",
    "sha",
    "store",
    "training",
    "verified_rows",
    "workload",
    "worlds",
    "write_csv",
]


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
            or row["feedback"] != "1"
            or row.get("shared_feedback", "0") != "0"
            or float(row.get("goal_mm", 400)) != 400
            or row["success"] not in ("0", "1")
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

    def send(self, step, path, *, out=None, **options):
        if self.errors:
            raise self.errors[0]
        if (
            len(self.sent) >= len(self.times)
            or step != self.times[len(self.sent)]
            or not path.is_file()
        ):
            raise ValueError("Unexpected checkpoint order or missing file")
        name = f"full-{step}"
        output = (out or self.out) / (name + ".csv")
        if output.exists() or any(x["output"] == str(output) for x in self.sent):
            raise ValueError("Native panel output must be fresh")
        item = {
            **options,
            "name": name,
            "checkpoint": str(path),
            "output": str(output),
        }
        published = perf_counter() - self.zero
        self.proc.stdin.write(json.dumps(item) + "\n")
        self.proc.stdin.flush()
        item["published_s"] = published
        self.sent.append(item)
        print("dispatch", item, flush=True)

    def drain(self):
        if len(self.sent) != len(self.times):
            raise RuntimeError("Missing checkpoint")
        self.proc.stdin.close()
        self.reader.join(timeout=900)
        if self.reader.is_alive():
            raise TimeoutError("Native audit took too long")
        if self.errors:
            raise self.errors[0]
        status = self.proc.wait(timeout=20)
        if status != 0 or len(self.sent) != len(self.receipts):
            raise RuntimeError(
                f"Incomplete native queue, exit {status}, "
                f"{len(self.receipts)}/{len(self.sent)} replies. See native.log"
            )

    def finish(self):
        """Original single-group protocol for callers that supply their own service."""
        self.drain()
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
    # The standard service runs through the project launcher. Test fixtures
    # and explicitly supplied worker programs keep their own command line.
    entry = ([str(ROOT / "train.py"), "native-eval"]
             if args.native.resolve() == NATIVE_SERVICE else [str(args.native)])
    cmd = [
        sys.executable,
        "-u",
        *entry,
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
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"Native service exited before ready ({proc.wait(timeout=10)}). See native.log"
                )
            ready = json.loads(line)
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
        slots=None,
        tile_pairs=None,
        **{k: getattr(args, k) for k in WARP_OPTIONS},
    ), cfg
