"""FP64 CUDA timings for the actual supervised actor and certified physics."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from lifters_direct import Direct
from lifters_env import Worlds
from lifters_inference import GraphInference
from lifters_queue import ContactQueue, CoupledGraph
from squat_bank import configure
from web_ppo import fingerprint, load, model_id, setup


class RetryProfile:
    """Exclusive retry intervals on the current CUDA stream, with overlapping causes."""

    def __init__(self):
        self.windows = []
        self.pending = None
        self.reasons = torch.zeros(6, device="cuda", dtype=torch.long)

    def begin(self, b, ids):
        self.reasons += (~(b.work.errors[ids] < b.limits)).sum(0)
        self.pending = torch.cuda.Event(enable_timing=True)
        self.pending.record()

    def finish(self):
        if self.pending is None:
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self.windows.append((self.pending, end))
        self.pending = None

    def report(self):
        return {
            "retry_ms": sum(a.elapsed_time(b) for a, b in self.windows),
            "batches": len(self.windows),
            "violations": self.reasons.tolist(),
        }


def timer(fn, n):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / n


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    ck = load(a.source)
    st = torch.load(a.student, map_location="cpu", weights_only=True)
    if st["source"] != fingerprint(a.source) or st["knee_model"] != model_id():
        raise ValueError("weights")
    p = Direct(ck["state"], 0.001)
    p.load_state_dict(st["policy"])
    p.cuda().eval()
    t = setup(400, "520-30")
    e = t.env
    try:
        e.reset(seed=7)
        configure(e)
        np.testing.assert_array_equal(e.session.names, ck["names"])
        w = Worlds(
            t,
            400,
            a.worlds,
            "cuda",
            a.geometry,
            a.muscle,
            not (a.contact_graph and a.collect),
        )
    finally:
        e.close()
    b = w.b
    x = w.observe()
    if a.collect:
        from lifters_stream import Stream

        w.accelerate(contact_graph=a.contact_graph)
        stream = Stream(w, 1, p)
        if a.profile:
            b.profile = RetryProfile()
        torch.manual_seed(7)
        torch.cuda.synchronize()
        start = time.perf_counter()
        noise = (
            torch.randn(a.steps, b.n, 438, device="cuda", dtype=torch.double)
            * a.explore
        )

        def progress(i, elapsed):
            if i % 4 == 0:
                print(
                    i,
                    round(i * b.n / elapsed, 1),
                    b.retry_count,
                    getattr(b, "recovered", 0),
                    b.profile.reasons.tolist() if a.profile else None,
                    b.work.errors.amax(0).tolist(),
                    flush=True,
                )

        _, stats = stream.collect(p, a.steps, noise, progress)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        print(
            json.dumps(
                dict(
                    stats,
                    worlds=b.n,
                    steps=a.steps,
                    explore=a.explore,
                    contact_graph=a.contact_graph,
                    recovered=getattr(b, "recovered", 0),
                    recovery_calls=getattr(b, "recovery_calls", 0),
                    elapsed_s=elapsed,
                    fps=stats["used"] / elapsed,
                    profile=b.profile.report() if a.profile else None,
                    errors=b.errors.amax(0).tolist(),
                )
            ),
            flush=True,
        )
        return
    g = GraphInference(p, x)
    if a.phases:
        from lifters_phases import profile

        return profile(w, g, a.steps, a.explore)
    for n in sorted({1, 32, a.worlds}):
        v = x[:1].repeat(n, 1).contiguous()
        gg = GraphInference(p, v)
        # Change inputs after capture to detect stale outputs.
        v[:, :10] += 0.001 * torch.randn_like(v[:, :10])
        err = max(
            (l - r).abs().max().item()
            for l, r in zip(gg(v), p.parameters_for_action(v), strict=True)
        )
        if err > 1e-10 or not np.isfinite(err):
            raise ValueError(err)
        print(
            json.dumps(
                {
                    "n": n,
                    "old_ms": timer(lambda v=v: p(v), 100),
                    "eager_ms": timer(lambda v=v: p.parameters_for_action(v), 100),
                    "graph_ms": timer(lambda gg=gg, v=v: gg(v), 100),
                    "max_delta": err,
                }
            ),
            flush=True,
        )
    print("obs_ms", timer(w.observe, 30), flush=True)
    w.capture_observation()
    print("graph_obs_ms", timer(w.observe, 30), flush=True)
    torch.testing.assert_close(w.observe(), x, atol=0, rtol=0)
    if a.hard:
        state, cmd = torch.load(a.hard, weights_only=True, map_location="cuda")
        u = cmd.expand(b.n, -1).contiguous()
        queue = ContactQueue("cuda")
        try:
            for split in (False, True):
                w.reset()
                for k, z in state.items():
                    if k != "push":
                        getattr(b, k)[0] = z[0]

                def trial(split=split):
                    if split:
                        queue.advance(b, u, w.limits, True, 5)
                    else:
                        for _ in range(5):
                            b.replay(u)

                if split:
                    b.coupled = CoupledGraph()
                ms = timer(trial, 1)
                if split:
                    print("coupled calls/misses", b.coupled.calls, b.coupled.misses)
                print(
                    "hard",
                    split,
                    ms,
                    queue.queued,
                    queue.overlap,
                    b.errors.amax(0).tolist(),
                    flush=True,
                )
                if not split:
                    reference = [getattr(b, k).clone() for k in ("q", "v", "act")]
                else:
                    for k, z in zip(("q", "v", "act"), reference, strict=True):
                        torch.testing.assert_close(
                            getattr(b, k), z, atol=1e-7, rtol=1e-7
                        )
        finally:
            queue.close()
            if hasattr(b, "coupled"):
                del b.coupled
    torch.manual_seed(7)
    noise = (
        torch.randn(a.steps, b.n, 438, device="cuda", dtype=torch.double) * a.explore
    )
    modes = ["shadow"] if a.shadow else ["baseline", "closed"]
    if a.isolate:
        modes.insert(1, "fixed")
    commands = []
    fixed_matches = True
    reference_obs = []
    for mode in modes:
        fast = mode != "baseline"
        w.reset()
        if a.schur and (not fast or a.shadow):
            b.enable_fast(w.prev)
        if fast:
            if a.contact_graph:
                if not hasattr(b, "recovery"):
                    w.accelerate(contact_graph=True)
            elif a.schur:
                from dip_schur import enable_schur

                enable_schur(b)
                b.schur_shadow = a.shadow
                b.backoff = b.fast_misses = 0
            else:
                b.enable_fast(w.prev)
            b.reuse_contact = a.reuse_contact
        b.retry_count = 0
        if a.profile:
            b.profile = RetryProfile()

        reports = []
        states = []
        differences = []

        def step(index, fast=fast, reports=reports, mode=mode, differences=differences):
            if mode == "fixed":
                reports.append(w.step(commands[index]))
                return
            obs = w.observe() if fast or a.schur else w._observe(w.prev)
            if fast or a.schur:
                mu, std, _ = g(obs)
            else:
                d, _ = p(obs)
                mu, std = d.mean, d.scale
            u = mu + std * noise[index]
            if a.isolate and not fast:
                commands.append(u.clone())
            if a.isolate and a.contact_graph:
                if not fast:
                    reference_obs.append(obs.clone())
                else:
                    differences.append(
                        (
                            (obs - reference_obs[index]).abs(),
                            (u - commands[index]).abs(),
                        )
                    )
            reports.append(w.step(u))

        times = []
        for i in range(a.steps):
            times.append(timer(lambda i=i, step=step: step(i), 1))
            states.append(torch.cat([b.q, b.v, b.act], 1))
            if i % 20 == 19:
                print("progress", fast, i + 1, b.retry_count, flush=True)
            if fast and i in (1, a.steps - 1):
                torch.testing.assert_close(
                    w.observe(), w._observe(w.prev), atol=0, rtol=0
                )
            if w.done.any() and not (i == a.steps - 1 and reports[-1][:, 8].all()):
                raise ValueError((i, b.errors.amax(0).tolist()))
        if differences:
            obs_diff, action_diff = [
                torch.stack(col) for col in zip(*differences, strict=True)
            ]
            # First instruction change in the trajectory with the largest drift.
            peak = int(action_diff.flatten().argmax())
            _, lane, muscle = np.unravel_index(peak, tuple(action_diff.shape))
            changed = action_diff[:, lane].amax(1) > 0
            if changed.any():
                first = int(torch.where(changed)[0][0])
                col = int(obs_diff[first, lane].argmax())
                print(
                    json.dumps(
                        {
                            "world": int(lane),
                            "first_command_step": first + 1,
                            "obs_column": col,
                            "obs_delta": float(obs_diff[first, lane, col]),
                            "command_delta": float(action_diff[first, lane].max()),
                            "peak_command_delta": float(action_diff.max()),
                            "peak_channel": int(muscle),
                        }
                    ),
                    flush=True,
                )
        m = torch.stack(reports)
        if a.shadow:
            print(
                json.dumps(
                    {
                        "shadow": dict(b.schur_stats),
                        "peak_mm": m[:, :, 0].max().item(),
                        "passed": int(m[:, :, 8].sum()),
                    }
                ),
                flush=True,
            )
            return
        if not fast:
            ref = m
            reference_states = torch.stack(states)
            q, v = b.q.clone(), b.v.clone()
        delta = (torch.stack(states) - reference_states).abs()
        qerr, verr, aerr = delta.split(
            (b.q.shape[1], b.v.shape[1], b.act.shape[1]), dim=2
        )
        print(
            json.dumps(
                {
                    "fast": fast,
                    "mode": mode,
                    "max_q": float(qerr.max()),
                    "max_v": float(verr.max()),
                    "max_act": float(aerr.max()),
                    "affected_worlds": int((delta.amax((0, 2)) > 0).sum()),
                    "support_mismatches": int((m[:, :, 2] != ref[:, :, 2]).sum()),
                    "schur": dict(getattr(b, "schur_stats", {})),
                    "total_ms": sum(times),
                    "profile": b.profile.report() if a.profile else None,
                    "max_state_delta": float(
                        (torch.stack(states) - reference_states).abs().max()
                    ),
                    "peak_mm": m[:, :, 0].max().item(),
                    "passed": int(m[:, :, 8].sum()),
                    "max_depth_error_mm": float(
                        (m[:, :, 0] - ref[:, :, 0]).abs().max()
                    ),
                    "n": b.n,
                    "steps": a.steps,
                    "p95_ms": np.percentile(times, 95),
                    "p99_ms": np.percentile(times, 99),
                    "max_ms": max(times),
                    "fps": b.n * 1000 / np.mean(times),
                    "retries": b.retry_count,
                    "fast_misses": getattr(b, "fast_misses", 0),
                    "dq": float((b.q - q).abs().max()),
                    "dv": float((b.v - v).abs().max()),
                    "errors": b.errors.amax(0).tolist(),
                }
            ),
            flush=True,
        )
        if mode == "fixed":
            fixed_matches = bool(
                (delta == 0).all()
                and (m[:, :, [2, 5, 7, 8, 9]] == ref[:, :, [2, 5, 7, 8, 9]]).all()
            )
            continue
        torch.testing.assert_close(
            m[:, :, [2, 5, 7, 8, 9]], ref[:, :, [2, 5, 7, 8, 9]], atol=0, rtol=0
        )
        torch.testing.assert_close(
            torch.stack(states), reference_states, atol=0, rtol=0
        )
        torch.testing.assert_close(q, b.q, rtol=0, atol=1e-7)
        torch.testing.assert_close(v, b.v, rtol=0, atol=1e-6)
        if not fixed_matches:
            raise AssertionError("fixed-command mismatch")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("source", "student", "geometry", "muscle"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--hard", type=Path)
    cli.add_argument("--worlds", type=int, default=128)
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--explore", type=float, default=0)
    cli.add_argument("--profile", action="store_true")
    cli.add_argument("--phases", action="store_true")
    cli.add_argument("--reuse-contact", action="store_true")
    cli.add_argument("--schur", action="store_true")
    cli.add_argument("--shadow", action="store_true")
    cli.add_argument("--isolate", action="store_true")
    cli.add_argument("--contact-graph", action="store_true")
    cli.add_argument("--collect", action="store_true")
    args = cli.parse_args()
    if (args.contact_graph or args.collect) and (
        (args.isolate and args.collect)
        or args.shadow
        or args.schur
        or args.phases
        or args.hard
    ):
        cli.error("contact graph and collection need a plain comparison")
    if min(args.steps, args.worlds) < 1:
        cli.error("invalid dimensions")
    if args.isolate and args.shadow:
        cli.error("choose either isolation or shadow mode")
    if args.isolate and not args.contact_graph:
        args.schur = True
    if args.shadow:
        args.schur = True
    run(args)
