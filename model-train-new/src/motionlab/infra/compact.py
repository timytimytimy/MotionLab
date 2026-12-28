"""Drop terminal worlds from paired PPO without resampling or changing their return.

Logical rows and actor batch shape never change. Only the physical batch shrinks.
There is one attempt per row and a fresh reset for every new PPO batch. A failed
row's first bad tick is recorded. Zero columns afterwards are padding, never data.
"""

from copy import copy

import torch


def _field(obj, name):
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


class _WarpBuckets:
    """Fixed CUDA graphs over decreasing capacities. No switch of integrator."""

    profile = None
    acceleration = None

    def __init__(self, world):
        import warp as wp

        if world.graph is not None or world.solver_trace is not None:
            raise ValueError("Attach compaction to a fresh standard WarpWorld")
        m = world.m
        if (
            m.opt.enableflags
            or m.nmocap
            or m.nplugin
            or m.nuserdata
            or m.opt.integrator
        ):
            raise ValueError("Unsupported history-dependent physical state")
        self.root = world
        self.buckets = {world.lanes: world}
        # MJWarp 3.16 assigns max(1, 6 // nworld) JᵀDJ reduction groups
        # on CPU. Crossing 4 -> 3 can reorder additions along a live rollout.
        # Preserve the starting group count, including for tiny CPU tests.
        floor = min(4, world.lanes) if world.device.type == "cpu" else 1
        self.sizes = sorted(
            {max(floor, (world.lanes * i + 7) // 8) for i in (1, 2, 3, 4, 6, 8)}
        )
        # The source arrays may be broadcast across repeated body cohorts. Expand
        # into writable per-world fields before capture, keeping the originals.
        self.tables = {}
        for name in world.changed_fields:
            src = _field(world.model, name)
            self.tables[name] = (src, wp.to_torch(src))
        self._allocate_fields(world.model, world.lanes)

    def _allocate_fields(self, model, size):
        import warp as wp

        for name, (src, _) in self.tables.items():
            prefix, _, key = name.rpartition(".")
            target = _field(model, prefix) if prefix else model
            setattr(
                target,
                key,
                wp.empty((size, *src.shape[1:]), dtype=src.dtype, device=src.device),
            )

    def _fill(self, world, logical, slots=None):
        import warp as wp

        lookup = {}
        for name, (_, field) in self.tables.items():
            if len(field) not in lookup:
                lookup[len(field)] = logical % len(field)
            target = wp.to_torch(_field(world.model, name))
            source = field.index_select(0, lookup[len(field)])
            if slots is None:
                target.copy_(source)
            else:
                target.index_copy_(0, slots, source)

    def start(self, initial):
        if self.profile is not None:
            self.profile.start()
        self.current = self.root
        self.initial = initial
        self.order = torch.arange(len(initial), device=initial.device)
        self.count = len(initial)
        self._fill(self.root, self.order)
        self.state = self.root.start(initial)
        return self.state

    def _pack(self, keep):
        import warp as wp

        from motionlab.infra.warp import WarpWorld

        old = self.current
        k = len(keep)
        size = next(s for s in self.sizes if s >= k)
        if self.profile is not None:
            self.profile.packing(old, size)
        # Pad with copies of surviving worlds, never previously failed worlds.
        # Their outputs never enter the actor, the statistics or the PPO loss.
        gather = keep[torch.arange(size, device=keep.device) % k]
        logical = self.order.index_select(0, gather)
        if size not in self.buckets:
            model = copy(self.root.model)
            model.stat = copy(model.stat)
            self._allocate_fields(model, size)
            new = WarpWorld(
                old.m,
                size,
                old.device,
                capture=old.capture,
                dynamics_only=old.dynamics_only,
                fused_mass=old.fused_mass,
                parallel_paths=old.parallel_paths,
                packed_model=(model, self.root.changed_fields),
            )
            if self.profile is not None:
                self.profile.attach(new)
            if self.acceleration is not None:
                self.acceleration.attach(new)
            self.buckets[size] = new
            self._fill(new, logical)
            # Warm up on genuine reset states only. Never integrate an extra
            # step on a live trajectory or call forward on transferred states.
            new.start(self.initial.index_select(0, logical))
        else:
            new = self.buckets[size]
            if old is new and self.acceleration is not None:
                if self.acceleration.repack(new, gather, logical):
                    self.count, self.order = k, logical
                    return
            self._fill(new, logical)
        # Euler 354 body: no plugins, external forces, sleep, mocap, user state
        # or changing equalities. All other work arrays are recomputed by step.
        for name in ("q", "v", "a", "time", "c0", "f0"):
            getattr(new, name).copy_(getattr(old, name).index_select(0, gather))
        for key in ("qacc_warmstart", "qacc"):
            src = wp.to_torch(getattr(old.data, key))
            wp.to_torch(getattr(new.data, key)).copy_(src.index_select(0, gather))
        self.current, self.count, self.order = new, k, logical

    def step(self, command, terminal):
        k, world = self.count, self.current
        if self.profile is not None:
            self.profile.before(world, k)
        slots = self.order[:k]
        state, score = world.step(command.index_select(0, self.order))
        # Check even padding lanes. Never hide a failed integration or overflow.
        full = score.new_zeros((self.root.lanes, score.shape[1]))
        full.index_copy_(0, slots, score[:k])
        full.masked_fill_(~torch.isfinite(score).all(), torch.nan)
        self.state.index_copy_(0, slots, state[:k])
        keep = (~terminal(score[:k])).nonzero().flatten()
        if self.profile is not None:
            self.profile.boundary(world)
        if not len(keep):
            self.count = 0
        elif len(keep) != k:
            self._pack(keep)
        if self.profile is not None:
            self.profile.finish(world, k, self.count)
        return self.state, full, world.lanes

    def close(self):
        for w in self.buckets.values():
            w.close()
        if self.acceleration is not None:
            self.acceleration.clear()


class CompactWorld:
    """Opt-in strict terminal-prefix collection, shared by CPU and Warp."""

    def __init__(self, world, *, terminal):
        if world.joint_trace is not None or world.engine not in ("native", "warp"):
            raise ValueError(
                "Terminal compaction requires strict, non-recovering episodes"
            )
        self.world = world
        self.terminal = terminal
        self.engine, self.device, self.dtype = world.engine, world.device, world.dtype
        self.lanes = world.lanes
        self.changed_fields = getattr(world, "changed_fields", [])
        self.warp = _WarpBuckets(world) if self.engine == "warp" else None

    def start(self, initial):
        self.physical_ticks = self.terminal_inclusive_ticks = 0
        self.active = torch.ones(self.lanes, device=self.device, dtype=torch.bool)
        self.live = self.lanes
        self.state = (self.warp or self.world).start(initial)
        return self.state

    def step(self, command):
        if not self.live:
            return self.state, self.state.new_zeros(
                (self.lanes, self.measurement_width)
            )
        self.terminal_inclusive_ticks += self.live
        if self.warp:
            self.state, score, cost = self.warp.step(command, self.terminal)
            self.live = self.warp.count
        else:
            cost = self.live
            self.state, score = self.world.step(command, active=self.active.numpy())
            score[~self.active] = 0
            finished = self.terminal(score)
            if finished.shape != self.active.shape or finished.dtype != torch.bool:
                raise ValueError("Expected one terminal flag per attempt")
            self.active &= ~finished
            self.live = int(self.active.sum())
        self.measurement_width = score.shape[1]
        self.physical_ticks += cost
        return self.state, score

    def close(self):
        (self.warp or self.world).close()


class PhysicsPool(_WarpBuckets):
    """A batch of same-topology Euler models, with different dimensions per job.

    The ordered physical model IDs repeat every root.lanes logical jobs.
    Callers supply the stop mask, task scoring and controller. The engine
    never infers a task from a particular joint, stance or target posture.
    """

    def __init__(self, world):
        super().__init__(world)
        self.device, self.dtype, self.m = world.device, world.dtype, world.m
        self.changed_fields, self.lanes = world.changed_fields, world.lanes

    def start_jobs(self, initial):
        n = self.root.lanes
        if len(initial) < n or len(initial) % n or self.root.joint_trace is not None:
            raise ValueError("Require whole model groups and irreversible terminals")
        # Cache only static references for the exact set of validated resets.
        # Recompute when task starts change. This is not a cache of step results.
        if not hasattr(self, "starts") or not torch.equal(initial, self.starts):
            self.starts = initial.clone()
            offsets = []
            for row in initial.split(n):
                super().start(row)
                offsets.append((self.root.c0.clone(), self.root.f0.clone()))
            self.com0, self.foot0 = (torch.cat(x) for x in zip(*offsets, strict=True))
        super().start(initial[:n])
        self.initial = initial
        self.next_job = n
        self.physical_ticks = self.terminal_inclusive_ticks = self.refills = 0
        self.state = initial.clone()
        self.ticks = torch.zeros(len(initial), dtype=torch.long, device=initial.device)
        self.available = torch.arange(len(initial), device=initial.device)

    def _restore(self, slots, jobs):
        """Only the retired worlds in this tick receive a new initial state."""
        import warp as wp

        w = self.current
        self._fill(w, jobs, slots)
        rows = self.initial.index_select(0, jobs)
        for dst, source in zip(
            (w.q, w.v, w.a), rows.split((w.m.nq, w.m.nv, w.m.na), dim=1), strict=True
        ):
            dst.index_copy_(0, slots, source)
        w.time.index_fill_(0, slots, 0)
        # No external forces, mocap, delayed controls, plugins, sleep or toggled
        # equalities in this backend. Control is always overwritten by step().
        for key in ("qacc", "qacc_warmstart"):
            wp.to_torch(getattr(w.data, key)).index_fill_(0, slots, 0)
        w.c0.index_copy_(0, slots, self.com0.index_select(0, jobs))
        w.f0.index_copy_(0, slots, self.foot0.index_select(0, jobs))
        self.order.index_copy_(0, slots, jobs)

    def advance(self, command, finished):
        """Return immutable logical indices and the measurement before any reset."""
        k, w = self.count, self.current
        if not k:
            raise RuntimeError("Queue exhausted")
        ids = self.order[:k].clone()
        age = self.ticks.index_select(0, ids)
        state, score = w.step(command.index_select(0, self.order))
        self.state.index_copy_(0, ids, state[:k])
        self.ticks.index_copy_(0, ids, age + 1)
        self.physical_ticks += w.lanes
        self.terminal_inclusive_ticks += k
        # Propagate device errors even on padding rows. The caller checks the
        # assembled batch before any update.
        metrics = score[:k].masked_fill(~torch.isfinite(score).all(), torch.nan)
        done = finished(age + 1, metrics)
        if done.shape != (k,) or done.dtype != torch.bool:
            raise ValueError("Expected one terminal flag per attempt")
        retired = done.nonzero().flatten()
        fill = min(len(retired), len(self.initial) - self.next_job)
        if fill:
            jobs = self.available[self.next_job : self.next_job + fill]
            self._restore(retired[:fill], jobs)
            self.next_job += fill
            self.refills += fill
        if len(retired) > fill:
            keep = ~done
            keep[retired[:fill]] = True
            remaining = keep.nonzero().flatten()
            if len(remaining):
                self._pack(remaining)
            else:
                self.count = 0
        return ids, age, metrics

    @property
    def active_jobs(self):
        return self.order[: self.count]
