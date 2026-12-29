"""One-shot local execution for independent training arms and dependent fits.

Resources are reservations per process, not changes to the training algorithms.
Each task continues to use its own checked workspace and checkpoint protocol.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import perf_counter

from motionlab.infra.storage import check_space
from .workspace import MIB, workdir


@dataclass(frozen=True)
class Job:
    name: str
    args: list[str]
    cpu: int
    gpu_mib: int
    disk_mib: int
    after: tuple[str, ...] = ()
    module: str = "motionlab.experiments.cli"


def command(job):
    if job.module == "motionlab.experiments.cli":
        if not job.args or job.args[0] == "batch":
            raise ValueError("Expected a training command, not a nested batch")
        return [
            sys.executable,
            "-u",
            str(Path(__file__).resolve().parents[2] / "train.py"),
            *job.args,
        ]
    if not re.fullmatch(r"motionlab(?:\.[a-zA-Z_]\w*)+", job.module):
        raise ValueError("Expected a MotionLab module")
    return [sys.executable, "-u", "-m", job.module, *job.args]


def validate(jobs, cpu, gpu_mib):
    names = set()
    if (
        not jobs
        or type(cpu) is not int
        or type(gpu_mib) is not int
        or cpu < 1
        or gpu_mib < 0
    ):
        raise ValueError("Invalid batch capacity")
    for j in jobs:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", j.name)
            or j.name in names
            or not isinstance(j.after, (list, tuple))
            or set(j.after) - names
            or any(type(v) is not int for v in (j.cpu, j.gpu_mib, j.disk_mib))
            or not 1 <= j.cpu <= cpu
            or not 0 <= j.gpu_mib <= gpu_mib
            or j.disk_mib < 1
            or not isinstance(j.args, list)
            or not all(isinstance(v, str) for v in j.args)
        ):
            raise ValueError(
                f"Check resources, arguments and earlier dependencies for {j.name!r}"
            )
        command(j)
        names.add(j.name)


def launch(job, run):
    # A fresh interpreter per arm avoids inheriting live GPU contexts. Never use a shell.
    env = dict(
        os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"
    )
    tail = bytearray()
    with subprocess.Popen(
        command(job),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    ) as p:
        with p.stdout:
            for block in iter(lambda: p.stdout.read(65536), b""):
                tail.extend(block)
                del tail[:-MIB]
        code = p.wait()
    run.disk.publish(job.name + ".log", MIB, lambda f: f.write(tail))
    return code


def dispatch(jobs, run, *, cpu, gpu_mib, execute=launch):
    """Schedule ready jobs as soon as a slot frees. Never start dependent work on failure."""
    validate(jobs, cpu, gpu_mib)
    pending = list(jobs)
    active = {}
    done = {}
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=min(cpu, len(jobs))) as pool:
        while pending or active:
            for job in pending.copy():
                if not set(job.after) <= done.keys():
                    continue
                occupied = [j for j, _ in active.values()]
                if (
                    job.cpu + sum(j.cpu for j in occupied) > cpu
                    or job.gpu_mib + sum(j.gpu_mib for j in occupied) > gpu_mib
                ):
                    continue
                # Do not let two children both claim the last usable space.
                peak = sum(1 + j.disk_mib for j in [job, *occupied])
                check_space(run.root, peak * MIB, run.disk.reserve)
                t = perf_counter()
                run.event("starting", name=job.name, offset_s=t - start)
                active[pool.submit(execute, job, run)] = job, t
                pending.remove(job)
            if not active:
                raise ValueError("Unschedulable dependency")
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                job, t = active.pop(future)
                status = future.result()
                elapsed = perf_counter() - t
                run.event("exit", name=job.name, code=status, seconds=elapsed)
                print(
                    job.name, "status", status, "seconds", round(elapsed, 2), flush=True
                )
                if status:
                    raise RuntimeError(
                        f"{job.name} failed ({status}). See {job.name}.log"
                    )
                done[job.name] = dict(start_s=t - start, seconds=elapsed)
    return dict(jobs=done, elapsed_s=perf_counter() - start)


def batch(opts):
    data = json.loads(opts.plan.read_text())
    jobs = [Job(**j) for j in data["jobs"]]
    validate(jobs, data["cpu"], data["gpu_mib"])
    with workdir(opts.out) as run:
        run.json("plan.json", data)
        report = dispatch(jobs, run, cpu=data["cpu"], gpu_mib=data["gpu_mib"])
        run.json("timing.json", report)
        print("batch seconds", round(report["elapsed_s"], 2), flush=True)
