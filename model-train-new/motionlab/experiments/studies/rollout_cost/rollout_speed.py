"""Timed physical rollouts of the actual policy. No weights leave the benchmark.

Includes the production solver and sensor checks. Short runs report timing
only. A full run times an update on scratch parameters and restores the input
policy before the next trial. Setup, warm-up and measured samples are separate.
"""

import argparse
import json
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch

from motionlab.body.resets import load_starts
from motionlab.body.subjects import build
from motionlab.data.artifacts import store
from motionlab.evaluation.replay import write_csv
from motionlab.experiments.studies._shared.family import (
    pack_pairs,
    pool_rollouts,
    projected_update,
    sample,
    subject_groups,
    training_batch,
)
from motionlab.infra.native import NativeWorld
from motionlab.models.latent import FamilyActor
from motionlab.models.policies import load_policy


class Timer:
    def __init__(self, device):
        self.cuda = device.type == "cuda"
        self.events = []

    def mark(self, name):
        if self.cuda:
            value = torch.cuda.Event(enable_timing=True)
            value.record()
        else:
            value = time.perf_counter()
        self.events.append((name, value))

    def finish(self):
        self.mark("end")
        if self.cuda:
            self.events[-1][1].synchronize()
        result = {}
        for (name, a), (_, b) in zip(self.events[:-1], self.events[1:], strict=True):
            seconds = a.elapsed_time(b) * 1.0e-3 if self.cuda else b - a
            result[name] = result.get(name, 0.0) + seconds
        return {k + "_s": v for k, v in result.items()}


def measure(actor, meta, worlds, starts, packed, pairs, ticks, index, seed):
    device = starts[0][0].device
    rng = torch.Generator(device=device).manual_seed(seed + 97)
    aux = (
        torch.Generator(device=device).manual_seed(seed + 157) if actor.count else None
    )
    backup = [w.detach().clone() for w in actor.parameters() if w.requires_grad]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timer = Timer(device)
    t0 = time.perf_counter()
    timer.mark("prepare")
    batches = [
        training_batch(x, c, n, index, meta, actor, rng, 0.00125, 0.00175, aux)
        for (x, c), n in zip(starts, pairs, strict=True)
    ]
    if packed:
        batches = [pack_pairs(batches)]
    output = [
        sample(world, actor, meta, *b, paired=True, profile=timer, ticks=ticks)
        for world, b in zip(worlds, batches, strict=True)
    ]
    full = ticks == meta["period"]
    valid = successes = kl = None
    if full:
        train, report, _ = pool_rollouts(output)
        valid, successes = report["valid"], report["successes"]
        timer.mark("update")
        kl = projected_update(actor, *train)["kl"]
    parts = timer.finish()
    elapsed = time.perf_counter() - t0
    if full:
        with torch.no_grad():
            for w, src in zip(
                [w for w in actor.parameters() if w.requires_grad], backup, strict=True
            ):
                w.copy_(src)
    lanes = 2 * sum(pairs)
    return {
        "lanes": lanes,
        "ticks": ticks,
        "steps": ticks * lanes,
        "full": int(full),
        "round": index,
        "seconds": elapsed,
        "steps_s": lanes * ticks / elapsed,
        "valid": valid,
        "successes": successes,
        "valid_s": valid / elapsed if full else None,
        "kl": kl,
        "report_s": 0.0,
        "update_s": 0.0,
        **parts,
    }


def benchmark(
    weights,
    web,
    out,
    lanes,
    *,
    device="cuda:0",
    ticks=None,
    repeat=2,
    split=False,
    threads=4,
    capture=True,
    seed=7,
    start_cache=None,
    trace_solver=False,
    dynamics_only=False,
):
    """Keep starts and random draws fixed across layout and performance variants."""
    actor, meta = load_policy(weights)
    if (
        not isinstance(actor, FamilyActor)
        or not actor.episodic
        or actor.interval * meta["block"] < meta["period"]
    ):
        raise ValueError("Use a full-episode contextual PPO policy")
    actor.eval()
    ticks = meta["period"] if ticks is None else ticks
    count = len(meta["conditions"])
    if (
        not (1 <= ticks <= meta["period"])
        or repeat <= 0
        or not lanes
        or any(n < 2 * count or n % (2 * count) for n in lanes)
    ):
        raise ValueError("Need complete pairs for every training condition")
    schedule = subject_groups(meta["conditions"], None, (1, 1, 1), count, True)
    out.mkdir(parents=True, exist_ok=False)
    setup = time.perf_counter()
    models = [build(s) for s, _, _ in schedule]
    if device == "native":
        if dynamics_only or trace_solver:
            raise ValueError("Requested Warp-only benchmark flags on native")
        scope = nullcontext()
        split = True
    else:
        from motionlab.infra.warp import WarpWorld, warp_scope

        scope = warp_scope(device)
    with scope:
        torch_device = torch.device("cpu" if device == "native" else device)
        actor = actor.to(torch_device)
        dtype = torch.float64 if device == "native" else torch.float32
        t0 = time.perf_counter()
        inputs = [
            load_starts(m, web, ww, s, torch_device, dtype, start_cache)
            for m, (s, ww, _) in zip(models, schedule, strict=True)
        ]
        if torch_device.type == "cuda":
            torch.cuda.synchronize(torch_device)
        config = {
            "device": device,
            "torch": str(torch.__version__),
            "weights": str(weights),
            "mode": actor.mode,
            "local": actor.local,
            "seed": seed,
            "trace_solver": trace_solver,
            "dynamics_only": dynamics_only,
            "tolerance": models[0].opt.tolerance,
            "iterations": models[0].opt.iterations,
            "ticks": ticks,
            "count": count,
            "start_s": time.perf_counter() - t0,
            "setup_s": time.perf_counter() - setup,
            "lane_schedule": lanes,
            "repeat": repeat,
            "split": split,
            "capture": capture and torch_device.type == "cuda",
            "name": torch.cuda.get_device_name(torch_device)
            if torch_device.type == "cuda"
            else "cpu",
        }
        print(json.dumps(config), flush=True)
        store(out / "config.json", config)
        rows = []
        for n in lanes:
            pairs = [k * n // (2 * count) for _, _, k in schedule]
            if torch_device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(torch_device)
            with ExitStack() as stack:
                start = time.perf_counter()
                worlds = []
                if split:
                    for m, p in zip(models, pairs, strict=True):
                        w = (
                            NativeWorld(m, 2 * p, threads)
                            if device == "native"
                            else WarpWorld(
                                m,
                                2 * p,
                                device,
                                capture=capture,
                                trace_solver=trace_solver,
                                dynamics_only=dynamics_only,
                            )
                        )
                        stack.callback(w.close)
                        worlds.append(w)
                else:
                    half = [i for i, p in enumerate(pairs) for _ in range(p)]
                    w = WarpWorld(
                        models[0],
                        n,
                        device,
                        capture=capture,
                        subjects=(models, half * 2),
                        trace_solver=trace_solver,
                        dynamics_only=dynamics_only,
                    )
                    stack.callback(w.close)
                    worlds.append(w)
                # Warm up compilation and capture without counting pre-roll as training.
                warm = measure(
                    actor,
                    meta,
                    worlds,
                    inputs,
                    not split,
                    pairs,
                    min(ticks, 8),
                    0,
                    seed,
                )
                warmup = time.perf_counter() - start
                setup_ticks = warm["steps"] + sum(
                    getattr(w, "warmup_steps", 0) for w in worlds
                )
                print("ready", n, round(warmup, 3), setup_ticks, flush=True)
                for i in range(repeat):
                    row = measure(
                        actor,
                        meta,
                        worlds,
                        inputs,
                        not split,
                        pairs,
                        ticks,
                        i,
                        seed + i,
                    )
                    used = 0.0
                    if trace_solver and device != "native":
                        trace = torch.cat(
                            [torch.stack(w.solver_trace) for w in worlds], -1
                        ).cpu()
                        nit, rows_used = trace.unbind(2)
                        row.update(
                            iter_mean=nit.float().mean().item(),
                            iter_max=nit.max().item(),
                            slowest_mean=nit.amax(-1).float().mean().item(),
                            slowest_p99=torch.quantile(
                                nit.amax(-1).float(), 0.99
                            ).item(),
                            nefc_max=rows_used.max().item(),
                        )
                    if torch_device.type == "cuda":
                        free, total = torch.cuda.mem_get_info(torch_device)
                        used = (total - free) / 1e9
                    row.update(
                        device=device,
                        layout="split" if split else "packed",
                        warmup_s=warmup,
                        setup_steps=setup_ticks,
                        graph=int(config["capture"]),
                        gpu_used_gb=used,
                    )
                    rows.append(row)
                    write_csv(out / "times.csv", rows)
                    print(json.dumps(row, allow_nan=False), flush=True)
    return rows


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("weights", "web", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--lanes", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start-cache", type=Path)
    parser.add_argument("--trace-solver", action="store_true")
    parser.add_argument("--dynamics-only", action="store_true")
    parser.add_argument("--split", action="store_true")
    parser.add_argument("--no-capture", dest="capture", action="store_false")
    benchmark(**vars(parser.parse_args()))
