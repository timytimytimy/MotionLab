"""Work-conserving MuJoCo Warp pool for a finite set of on-policy attempts.

A physical slot is not an episode, a policy row or a perturbation pair. Reset
only retired slots from validated standing starts, never from another rollout.
The queue is finite so shorter attempts do not change the sampling distribution.
"""

import torch

from compact_rollout import _WarpBuckets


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


@torch.no_grad()
def collect_pool(
    pool,
    actor,
    meta,
    start,
    condition,
    sigma,
    rng,
    *,
    terminal,
    score,
    keep_metrics=False,
    noise_tile=None,
    profile=None,
):
    """Same paired 354-channel actor, credit, and PPO replay as motor_ppo.collect."""
    from motor_ppo import Rollout

    period, block = meta["period"], meta["block"]
    nj = len(start)
    pairs = nj // 2
    if not (
        0 < sigma < 1
        and nj % 2 == 0
        and torch.equal(start[:pairs], start[pairs:])
        and torch.equal(condition[:pairs], condition[pairs:])
    ):
        raise ValueError("Expected matched starts and opposite paired exploration")
    if profile:
        profile.mark("reset")
    pool.start_jobs(start)
    # PPO replays nj rows at a time. The physical queue must not change the
    # computation shape of the policy (which can select a different GEMM).
    n = nj
    if profile:
        profile.mark("actor")
    # Memory=None is not equivalent to a zero vector here. Run the first
    # decision once per job on the actual reset state with the true initial prior.
    ctx = actor.context(condition, start)
    first = []
    hidden = []
    for a in range(0, nj, n):
        sl = slice(a, a + n)
        mean, h = actor(start[sl], tuple(v[sl] if v is not None else None for v in ctx))
        first.append(mean)
        hidden.append(h)
    memory = torch.cat(hidden)
    decisions = (period + block - 1) // block
    states = start.new_zeros((decisions, *start.shape))
    states[0].copy_(start)
    means = mean.new_zeros((decisions, nj, mean.shape[-1]))
    means[0].copy_(torch.cat(first))
    if profile:
        profile.mark("explore")
    streams = noise_tile or [rng]
    if pairs % len(streams):
        raise ValueError("Invalid exploration stream count")
    noise = torch.empty_like(means)
    for row in noise:
        for target, g in zip(row[:pairs].chunk(len(streams)), streams, strict=True):
            target.normal_(generator=g)
        torch.neg(row[:pairs], out=row[pairs:])
    commands = (means[0] + sigma * noise[0]).clamp(0, 1).to(start.dtype)
    values = start.new_zeros((period, nj, 12))

    def finished(length, metrics):
        return (length >= period) | terminal(metrics)

    t = 0
    while pool.count:
        if t and (pool.refills or t % block == 0):
            if profile:
                profile.mark("actor")
            ids = pool.active_jobs
            age = pool.ticks[ids]
            due = ids[(age > 0) & (age % block == 0)]
            if len(due):
                # Pad to a common inference batch to avoid changes in GEMM
                # algorithms when a single trajectory needs an action.
                # Preserve logical row order as well as the inference width.
                mu, h = actor(pool.state, ctx, memory)
                at = pool.ticks[due] // block
                states[at, due] = pool.state[due]
                means[at, due] = mu[due]
                memory[due] = h[due]
                commands[due] = (
                    (mu[due] + sigma * noise[at, due]).clamp(0, 1).to(start.dtype)
                )
        if profile:
            profile.mark("physics")
        ids, age, metrics = pool.advance(commands, finished)
        values[age, ids] = metrics
        t += 1
    if profile:
        profile.mark("credit")
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite or overflow in queued physics")
    outcome = score(values, meta["goal"])
    if keep_metrics:
        outcome["measures"] = values
    if not torch.equal(pool.ticks, (outcome["valid"] + 1).clamp_max(period)):
        raise RuntimeError("Queue lost or repeated a transition")
    active = (
        torch.arange(0, period, block, device=start.device)[:, None] <= outcome["valid"]
    )
    return Rollout(states, condition, means, noise, active, outcome, float(sigma))
