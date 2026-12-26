"""Optional reduced dynamics solvers for the unloaded development body."""

import numpy as np


def direct(A, b, B, offset, d, surface, warm):
    """Exact on the sticking/equality branch. Caller checks native residual."""
    from rib_elastic import K_N_M

    if not (hasattr(surface, "L") and hasattr(surface, "G")):
        return None
    tangent = B.T * d.efc_D
    H = A + tangent @ B
    rhs = -b - tangent @ offset
    active = surface.y > surface.L @ warm
    if active.any():
        T = K_N_M * surface.G[active].T
        H += T @ surface.L[active]
        rhs += T @ surface.y[active]
    try:
        return np.linalg.solve(H, rhs)
    except np.linalg.LinAlgError:
        return None


# One packed FP64 slot per worker. No simulation state is shared between bodies.
N = 121
ROWS = 96
WIDTH = N + 1
HEIGHT = N + ROWS + 6


def pack(slot, A, b, B, offset, d, surface, warm):
    if (
        len(b) != N
        or len(B) > ROWS
        or not hasattr(surface, "L")
        or surface.L.shape != (2, N)
    ):
        return False
    slot[:N, :N] = A
    slot[:N, N] = -b
    rows = slot[N : N + ROWS]
    rows[: len(B), :N] = B
    rows[: len(B), N] = -offset
    rows[len(B) :] = 0
    slot[-6] = 0
    slot[-6, : len(B)] = d.efc_D
    slot[-5:-3, :N] = surface.G
    slot[-3:-1, :N] = surface.L
    slot[-3:-1, N] = surface.y
    slot[-1, :N] = warm
    slot[-1, N] = 0
    slot[-5:-3, N] = 0
    return True


def batch_solve(data, stiffness):
    """Batched projected equations, including backward shoulder compression."""
    import torch

    rows = data[:, N : N + ROWS]
    term = rows[:, :, :N].mT * data[:, None, -6, :ROWS]
    tissue = data[:, -3:-1]
    active = tissue[:, :, N:] > tissue[:, :, :N] @ data[:, -1:, :N].mT
    G = data[:, -5:-3, :N] * active * stiffness
    system = data[:, :N] + term @ rows + G.mT @ tissue
    return torch.linalg.solve_ex(system[:, :, :N], system[:, :, N], check_errors=False)


class DeviceRequest:
    def __init__(self, channels):
        self.index = channels.counter.value
        self.channels = channels
        self.slot = np.frombuffer(channels.frames).reshape(-1, HEIGHT, WIDTH)[
            self.index
        ]

    def __call__(self, *args):
        if not pack(self.slot, *args):
            return None
        c = self.channels
        event = c.ready[self.index]
        event.clear()
        c.pending.put(self.index)
        if not event.wait(90) or c.failed.is_set():
            raise RuntimeError("device dynamics worker stopped")
        return self.slot[-1, :N].copy()


class GraphSolve:
    """Reuse captured CUDA work and pinned transfers across physics substeps."""

    def __init__(self, capacity):
        import torch
        from rib_elastic import K_N_M

        self.host = torch.zeros(
            (capacity, HEIGHT, WIDTH), dtype=torch.float64, pin_memory=True
        )
        self.host[:, :N, :N] = torch.eye(N)
        self.output = torch.empty((capacity, N), dtype=torch.float64, pin_memory=True)
        self.data = self.host.cuda()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                batch_solve(self.data, K_N_M)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.x, status = batch_solve(self.data, K_N_M)
            self.x.masked_fill_((status != 0)[:, None], float("nan"))

    def run(self, slots, idx):
        count = len(idx)
        np.take(slots, idx, axis=0, out=self.host[:count].numpy(), mode="clip")
        self.data[:count].copy_(self.host[:count], non_blocking=True)
        self.graph.replay()
        self.output[:count].copy_(self.x[:count])
        slots[idx, -1, :N] = self.output[:count].numpy()


class Channels:
    def __init__(self, ctx, n):
        self.frames = ctx.RawArray("d", n * HEIGHT * WIDTH)
        self.counter = ctx.Value("i", 0)
        self.ready = [ctx.Event() for _ in range(n)]
        self.failed = ctx.Event()
        self.pending = ctx.Queue()

    def attach(self):
        with self.counter.get_lock():
            worker = DeviceRequest(self)
            self.counter.value += 1
            return worker

    def serve(self, futures, device="cuda"):
        from queue import Empty

        import torch
        from rib_elastic import K_N_M

        slots = np.frombuffer(self.frames).reshape(-1, HEIGHT, WIDTH)
        calls = lanes = 0
        graphs = {}
        try:
            while not all(f.done() for f in futures):
                try:
                    idx = [self.pending.get(timeout=0.01)]
                except Empty:
                    continue
                while len(idx) < len(slots):
                    try:
                        idx.append(self.pending.get_nowait())
                    except Empty:
                        break
                if device == "cuda" and len(idx) <= 16:
                    capacity = 1 << (len(idx) - 1).bit_length()
                    if capacity not in graphs:
                        graphs[capacity] = GraphSolve(capacity)
                    graphs[capacity].run(slots, idx)
                else:
                    data = torch.from_numpy(slots[idx]).to(device)
                    a, status = batch_solve(data, K_N_M)
                    a.masked_fill_((status != 0)[:, None], float("nan"))
                    slots[idx, -1, :N] = a.cpu().numpy()
                for i in idx:
                    self.ready[i].set()
                calls += 1
                lanes += len(idx)
        except BaseException:
            self.failed.set()
            for ev in self.ready:
                ev.set()
            raise
        return calls, lanes
