"""Separate failed contact lanes from the speculative physics stream."""

import copy
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import torch


def subset(b, ids):
    other = copy.copy(b)
    other.n = len(ids)
    for name in b.state:
        setattr(other, name, getattr(b, name)[ids].contiguous())
    return other


class ContactQueue:
    """One independent retry stream per shard. Join at the next observation."""

    def __init__(self, device, screen=5):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="contact")
        self.stream = (
            torch.cuda.Stream() if torch.device(device).type == "cuda" else None
        )
        self.screen = screen
        self.queued = 0
        self.wait = 0.0
        self.overlap = 0

    def close(self):
        self.pool.shutdown(wait=True)

    @torch.no_grad()
    def finish(self, b, u, left, limits, ready):
        with torch.cuda.stream(self.stream) if self.stream else nullcontext():
            if ready is not None:
                self.stream.wait_event(ready)
                u.record_stream(self.stream)
                for name in b.state:
                    getattr(b, name).record_stream(self.stream)
            for _ in range(left):
                b.tick(u)
                if not (b.errors < limits).all(1).any().item():
                    break
            if self.stream:
                self.stream.synchronize()
        return b

    @torch.no_grad()
    def advance(self, b, u, limits, graph, ticks=20):
        pending = []
        active = torch.ones(b.n, dtype=torch.bool, device=u.device)
        for tick in range(ticks):
            if graph:
                b.command.copy_(u)
                b.graph.replay()
                proposal = b.work
                ids = torch.where(active & b.needs_retry)[0]
                b.retry_count += len(ids)
                if len(ids):
                    trial = subset(b, ids)
                    trial.tick(u[ids], refinements=self.screen, screen=True)
                    for k in b.state:
                        getattr(proposal, k)[ids] = getattr(trial, k)
            else:
                proposal = copy.copy(b)
                for k in b.state:
                    setattr(proposal, k, getattr(b, k).clone())
                proposal.tick(u, refinements=self.screen, screen=True)
            ok = (proposal.errors < limits).all(1)
            ids = torch.where(active & ~ok)[0]
            if len(ids):
                self.queued += len(ids)
                retry, cmd = subset(b, ids), u[ids].contiguous()
                ready = (
                    torch.cuda.current_stream().record_event() if self.stream else None
                )
                pending.append(
                    (
                        ids,
                        self.pool.submit(
                            self.finish, retry, cmd, ticks - tick, limits, ready
                        ),
                    )
                )
                active[ids] = False
                if not active.any().item():
                    break
            if pending:
                self.overlap += 1
            for k in b.state:
                dst = getattr(b, k)
                src = getattr(proposal, k)
                if pending:
                    src = torch.where(
                        active.view(-1, *([1] * (dst.ndim - 1))), src, dst
                    )
                dst.copy_(src)
        if pending:
            start = time.monotonic()
            for ids, job in pending:
                out = job.result()
                for k in b.state:
                    src = getattr(out, k)
                    if self.stream:
                        src.record_stream(torch.cuda.current_stream())
                    getattr(b, k)[ids] = src
            self.wait += time.monotonic() - start


class CoupledGraph:
    """Replay the full coupled Newton budget. Continue with the original solver on a miss."""

    def __init__(self):
        self.graph = None
        self.calls = self.misses = 0

    @torch.no_grad()
    def __call__(
        self,
        data,
        damping,
        velocity,
        h,
        corrections,
        solve,
        initial,
        sticking,
        *,
        unilateral,
    ):
        from dip_dynamics import projected_step

        j, rhs, dt, ids = unilateral
        assert ids is None and len(data) == 1 and corrections >= 3
        args = data, sticking, j, rhs
        if self.graph is None:
            self.inputs = [v.clone() for v in args]
            a, b, c, d = self.inputs
            self.dt = dt
            self.solver = solve

            def proposal():
                return projected_step(
                    a,
                    None,
                    None,
                    None,
                    corrections,
                    solve,
                    None,
                    b,
                    unilateral=(c, d, dt, None),
                    early_exit=False,
                )

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    proposal()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.graph, stream=stream, capture_error_mode="thread_local"
            ):
                self.out = proposal()
                self.accept = (self.out[3] == 0).all() & (
                    self.out[2].abs().max() < 1e-9
                )
        if self.dt != dt or self.solver is not solve:
            raise ValueError("coupled graph belongs to another solver")
        for dst, src in zip(self.inputs, args, strict=True):
            dst.copy_(src)
        self.graph.replay()
        self.calls += 1
        if self.accept.item():
            return tuple(z.clone() if z is not None else None for z in self.out)
        self.misses += 1
        return projected_step(
            data,
            damping,
            velocity,
            h,
            corrections,
            solve,
            initial,
            sticking,
            unilateral=unilateral,
        )
