"""Optional per-bucket timing of the same graph used for physical rollouts.

No task or training policy is visible here. A graph owns its own event handles.
Read them before its next replay, outside graph capture. Profiling runs are never
used for throughput; only sampled ticks wait for device results.
"""

from collections import Counter, defaultdict
from statistics import mean
from time import perf_counter


class TickEvents:
    def __init__(self, world):
        self.gpu = world.device.type == "cuda"
        self.points = []
        if self.gpu:
            import warp as wp

            self.wp = wp

    def stamp(self):
        if not self.gpu:
            return perf_counter()
        event = self.wp.Event(enable_timing=True)
        self.wp.record_event(event, external=True)
        return event

    def elapsed(self, a, b):
        if not self.gpu:
            return (b - a) * 1000.0
        return self.wp.get_event_elapsed_time(a, b, synchronize=False)

    def mark(self, stage):
        if stage == "input":
            self.points.clear()
        self.points.append((stage, self.stamp()))

    def read(self):
        if self.gpu:
            self.wp.synchronize_stream()
        counts = Counter(label for label, _ in self.points)
        if (
            counts["solver"] != 5
            or counts["output"] != 1
            or self.points[-1][0] != "end"
        ):
            raise RuntimeError("Incomplete physics event sequence")
        ms = Counter()
        for (name, a), (_, b) in zip(self.points, self.points[1:]):
            ms[name] += self.elapsed(a, b)
        return dict(ms)


class PhysicalProfile:
    def __init__(self, stride=23):
        if stride < 1:
            raise ValueError("Stride must be positive")
        self.stride = stride
        self.enabled = False
        self.rows = []
        self.groups = defaultdict(Counter)
        self.index = 0
        self.round = 0
        self.active = False

    def install(self, env):
        if not getattr(env, "warp", None) or not env.world.dynamics_only:
            raise ValueError(
                "Detailed timing requires the compact Warp dynamics backend"
            )
        buckets = env.warp
        if len(buckets.buckets) != 1 or buckets.root.graph is not None:
            raise ValueError("Register prior to graph capture")
        if buckets.acceleration is not None and buckets.acceleration.concurrent:
            raise ValueError("Overlapping stages do not have additive serial timings")
        buckets.profile = self
        self.attach(buckets.root)

    def attach(self, world):
        world.timing = TickEvents(world)
        world.integrate.keywords["mark"] = world.timing.mark

    def start(self):
        if self.enabled:
            self.round += 1
            self.index = 0

    def before(self, world, live):
        self.active = self.enabled and (self.index + self.round - 1) % self.stride == 0
        if self.enabled:
            self.index += 1
            self.groups[world.lanes].update(ticks=1, live=live)
        if self.active:
            self.begin = world.timing.stamp()

    def boundary(self, world):
        if self.active:
            self.after = world.timing.stamp()

    def packing(self, world, size):
        if self.enabled:
            self.groups[world.lanes][
                "same_size" if world.lanes == size else "resize"
            ] += 1

    def finish(self, world, live, remaining):
        if not self.active:
            return
        trace = world.timing
        done = trace.stamp()
        ms = trace.read()
        ms["gather"] = trace.elapsed(self.begin, trace.points[0][1])
        ms["filter"] = trace.elapsed(trace.points[-1][1], self.after)
        ms["repack"] = trace.elapsed(self.after, done)
        import warp as wp

        rows = wp.to_torch(world.data.nefc)[:live]
        iters = wp.to_torch(world.data.solver_niter)[:live]
        # Counts are snapshots of the final substep. No reduction includes fillers.
        self.rows.append(
            dict(
                rollout=self.round,
                tick=self.index - 1,
                capacity=world.lanes,
                live=live,
                remaining=remaining,
                ms=ms,
                constraints_mean=float(rows.float().mean()),
                constraints_max=int(rows.max()),
                iterations_mean=float(iters.float().mean()),
                iterations_max=int(iters.max()),
            )
        )

    def report(self):
        if not self.rows:
            raise ValueError("No diagnostic samples")
        times = {k: mean(r["ms"][k] for r in self.rows) for k in self.rows[0]["ms"]}
        return dict(
            stride=self.stride,
            rollouts=self.round,
            buckets=dict(self.groups),
            physical_ticks=sum(n * c["ticks"] for n, c in self.groups.items()),
            terminal_inclusive_ticks=sum(c["live"] for c in self.groups.values()),
            mean_ms=times,
            samples=self.rows,
        )
