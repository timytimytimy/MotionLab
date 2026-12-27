"""Intrusive phase timing for a single accelerated rollout. No weight updates."""

import json
import time
from collections import defaultdict
from unittest.mock import patch

import dip_batch
import torch


class Trace:
    def __init__(self):
        self.ms = defaultdict(float)
        self.calls = defaultdict(int)
        self.graphs = {}
        self.live = []
        self.pending = []

    def remember(self, b, ids):
        self.expected = b.blade_cache[1], ids

    def instrument(self, kind, fn):
        def call(*args, **kwargs):
            capture = torch.cuda.is_current_stream_capturing()
            if self.static and not capture:
                return fn(*args, **kwargs)
            if kind == "solve":
                self.iteration += 1
            zone = (
                "start"
                if self.iteration == 0
                else "first"
                if self.iteration == 1
                else "repeat"
            )
            events = self.graphs[self.mode] if capture else self.live
            key = f"{self.mode}.{zone}.{kind}"
            begin = torch.cuda.Event(enable_timing=True, external=capture)
            end = torch.cuda.Event(enable_timing=True, external=capture)
            begin.record()
            result = fn(*args, **kwargs)
            end.record()
            events.append((key, begin, end))
            if key == "retry.start.mesh" and hasattr(self, "expected"):
                best, ids = self.expected
                cache_begin = torch.cuda.Event(enable_timing=True)
                cache_end = torch.cuda.Event(enable_timing=True)
                cache_begin.record()
                cached = best.index_select(0, ids)
                cache_end.record()
                events.append(("probe.witness.copy", cache_begin, cache_end))
                self.mismatch += (cached != result[-1][1]).any(2).sum()
                self.sides += 2 * len(ids)
            return result

        return call

    def flush(self):
        # Each static graph can run at most once per physics substep.
        torch.cuda.current_stream().synchronize()
        for mode in self.pending:
            self.live.extend(self.graphs[mode])
        for key, start, end in self.live:
            self.ms[key] += start.elapsed_time(end)
            self.calls[key] += 1
        self.pending.clear()
        self.live.clear()


class TimedGraph:
    def __init__(self, graph, trace, mode):
        self.graph, self.trace, self.mode = graph, trace, mode

    def replay(self):
        self.graph.replay()
        self.trace.pending.append(self.mode)


@torch.no_grad()
def profile(w, policy, steps, explore):
    trace = Trace()
    tick = dip_batch.Batch.tick
    replay = dip_batch.Batch.replay

    def measured_tick(b, *args, **kwargs):
        trace.static = kwargs.get("static", False)
        trace.mode = (
            ("short" if getattr(b, "speculative_refinements", 3) == 1 else "full")
            if trace.static
            else "retry"
        )
        if torch.cuda.is_current_stream_capturing():
            trace.graphs[trace.mode] = []
        trace.iteration = 0
        return tick(b, *args, **kwargs)

    def measured_replay(b, u):
        replay(b, u)
        trace.flush()

    b = w.b
    trace.mismatch = torch.zeros((), device=b.q.device, dtype=torch.long)
    trace.sides = 0
    w.reset()
    w.capture_observation()
    trace.static = True
    with (
        patch.object(dip_batch.Batch, "tick", measured_tick),
        patch.object(dip_batch.Batch, "replay", measured_replay),
        patch.object(
            dip_batch.Blades,
            "__call__",
            trace.instrument("mesh", dip_batch.Blades.__call__),
        ),
        patch.object(
            dip_batch,
            "projected_step",
            trace.instrument("solve", dip_batch.projected_step),
        ),
    ):
        b.capture(w.prev)
        b.enable_fast(w.prev)
        if hasattr(b, "blade_cache"):
            b.probe_contact = trace.remember
        b.graph = TimedGraph(b.graph, trace, "full")
        b.fast.graph = TimedGraph(b.fast.graph, trace, "short")
        torch.manual_seed(7)
        noise = (
            torch.randn(steps, b.n, 438, device="cuda", dtype=torch.double) * explore
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        reports = []
        for i, z in enumerate(noise):
            mu, std, _ = policy(w.observe())
            m = w.step(mu + std * z)
            reports.append(m)
            if w.done.any() and not (i == steps - 1 and m[:, 8].all()):
                raise ValueError((i, b.errors.amax(0).tolist()))
            if (i + 1) % 40 == 0 or i + 1 == steps:
                elapsed = (time.perf_counter() - start) * 1000
                print(
                    json.dumps(
                        {
                            "checked_sides": trace.sides,
                            "mismatch": trace.mismatch.item(),
                            "step": i + 1,
                            "worlds": b.n,
                            "elapsed_ms": elapsed,
                            "ms": trace.ms,
                            "calls": trace.calls,
                            "retries": b.retry_count,
                            "peak_mm": float(torch.stack(reports)[:, :, 0].max()),
                            "passed": int(m[:, 8].sum()),
                        }
                    ),
                    flush=True,
                )
