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


def sticking_system(data):
    """Shared coefficient and RHS block, valid only within one substep."""
    rows = data[:, N : N + ROWS]
    term = rows[:, :, :N].mT * data[:, None, -6, :ROWS]
    return data[:, :N] + term @ rows


def batch_solve(data, stiffness, solve=None, sticking=None):
    """Batched projected equations, including backward shoulder compression."""
    import torch

    if sticking is None:
        sticking = sticking_system(data)
    n = sticking.shape[1]
    tissue = data[:, -3:-1]
    active = tissue[:, :, n:] > tissue[:, :, :n] @ data[:, -1:, :n].mT
    G = data[:, -5:-3, :n] * active * stiffness
    system = sticking + G.mT @ tissue
    if solve is not None:
        return solve(system[:, :, :n], system[:, :, n])
    return torch.linalg.solve_ex(system[:, :, :n], system[:, :, n], check_errors=False)


class DeviceRequest:
    def __init__(self, channels):
        self.index = channels.counter.value
        self.channels = channels
        self.slot = np.frombuffer(channels.frames).reshape(-1, HEIGHT, WIDTH)[
            self.index
        ]

    def __call__(self, *args):
        if self.channels.cones and not supported_contacts(args[4]):
            return None
        if not pack(self.slot, *args):
            return None
        self.submit(self.index)
        return self.slot[-1, :N].copy()

    def fibers(self, length, prev, activation, dt):
        if dt != self.channels.h or np.shape(activation) != (416,):
            raise ValueError("unexpected fiber inputs")
        buf = self.slot.reshape(-1)[: 3 * 416].reshape(3, 416)
        buf[:] = length, prev, activation
        if not np.isfinite(buf).all() or np.any((buf[2] < 0) | (buf[2] > 1)):
            raise ValueError("fiber state")
        self.submit(-1 - self.index)
        if not np.isfinite(buf).all():
            raise ValueError("fiber")
        return buf.copy()

    def submit(self, code):
        c = self.channels
        event = c.ready[self.index]
        event.clear()
        c.pending.put(code)
        if not event.wait(90) or c.failed.is_set():
            raise RuntimeError("device dynamics worker stopped")


class GraphSolve:
    """Reuse captured CUDA work and pinned transfers across physics substeps."""

    def __init__(self, capacity, cones=False):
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

        def solve():
            if cones:
                a, _, r, status = projected_step(self.data, None, None, None)
                return a, status | (r.abs().amax(1) >= 1e-9).int()
            return batch_solve(self.data, K_N_M)

        with torch.cuda.stream(stream):
            for _ in range(3):
                solve()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.x, status = solve()
            self.x.masked_fill_((status != 0)[:, None], float("nan"))

    def run(self, slots, idx):
        count = len(idx)
        np.take(slots, idx, axis=0, out=self.host[:count].numpy(), mode="clip")
        self.data[:count].copy_(self.host[:count], non_blocking=True)
        self.graph.replay()
        self.output[:count].copy_(self.x[:count])
        slots[idx, -1, :N] = self.output[:count].numpy()


class Channels:
    def __init__(self, ctx, n, cones=False):
        self.cones = cones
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

    def serve(self, futures, device="cuda", fibers=None):
        self.fiber_calls = 0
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
                muscle_ids = [-1 - i for i in idx if i < 0]
                if muscle_ids:
                    fibers.run(slots, muscle_ids)
                    self.fiber_calls += len(muscle_ids)
                    for i in muscle_ids:
                        self.ready[i].set()
                    idx = [i for i in idx if i >= 0]
                    if not idx:
                        continue
                if device == "cuda" and len(idx) <= 16:
                    capacity = 1 << (len(idx) - 1).bit_length()
                    if capacity not in graphs:
                        graphs[capacity] = GraphSolve(capacity, self.cones)
                    graphs[capacity].run(slots, idx)
                else:
                    data = torch.from_numpy(slots[idx]).to(device)
                    if self.cones:
                        a, _, _, status = projected_step(data, None, None, None)
                    else:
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


def contact_residual(J, rhs, a, lam, dt, r, status):
    slack = (J @ a).squeeze(-1) - rhs
    r = r - J.mT @ lam.unsqueeze(-1)
    invalid = (
        (lam < -1e-10)
        | (slack * dt**2 < -1e-12)
        | ((lam > 1e-10) & (slack.abs() * dt**2 > 1e-12))
    )
    status = status | invalid.any(1).int()
    return r, status


def projected_step(
    data,
    damping,
    velocity,
    h,
    corrections=4,
    solve=None,
    initial=None,
    sticking=None,
    cone_weights=None,
    unilateral=None,
    early_exit=True,
    prefix=None,
    shoulder=None,
    initial_lam=None,
    reaction_history=None,
    regime=None,
):
    """FP64 reduced step for 45 equalities and isotropic unit 3D cones.

    Geometry, including the final discrete shoulder normal, is supplied by
    the caller. Return the native-equation residual for acceptance checks.
    """
    import torch
    from rib_elastic import K_N_M

    n = data.shape[2] - 1
    eq = 45 if cone_weights is None else 0
    mass = data[:, :n, :n]
    negative_bias = data[:, :n, n:]
    rows = data[:, n:-6]
    B = rows[:, :, :n]
    weights = data[:, -6, :ROWS, None] if cone_weights is None else cone_weights
    # Checking a reconstructed candidate needs only the original residual.
    if sticking is None and (initial is None or corrections):
        if cone_weights is not None:
            raise ValueError("condensed solve requires its sticking system")
        sticking = sticking_system(data)
    base = sticking[:, :, :n] if corrections else None
    contacts = B[:, eq:].reshape(len(data), -1, 3, n)
    normal = contacts[:, :, 0]
    tangents = contacts[:, :, 1:]
    direction = data[:, -5:-3, :n]
    tissue = data[:, -3:-1]
    L = tissue[:, :, :n]
    if initial is None:
        a, status = batch_solve(data, K_N_M, solve, sticking)
    else:
        a = initial
        status = data.new_zeros(len(data), dtype=torch.int32)
    if (
        cone_weights is not None
        and n == 34
        and B.size(1) == 48
        and getattr(solve, "cones", None)
        and torch.cuda.is_current_stream_capturing()
    ):
        a, status = solve.correct(data, weights, a, corrections, status)
        return a, None, None, status
    a = a.unsqueeze(-1)
    if unilateral is not None:
        from dip_lifters import constrained_step

        J, rhs, dt, ids = unilateral
        lam = torch.zeros_like(rhs) if initial_lam is None else initial_lam
    for iteration in range(corrections + 1):
        jar = B @ a - rows[:, :, n:]
        cone = jar[:, eq:].reshape(len(data), -1, 3)
        z = cone[:, :, :1]
        t = cone[:, :, 1:]
        norm = torch.linalg.vector_norm(t, dim=2, keepdim=True)
        unit = t / norm.clamp_min(1e-30)
        sliding = z.abs() < norm
        free = z >= norm
        scale = (norm - z) * 0.5
        outward = torch.cat((-torch.ones_like(z), unit), dim=-1)
        proj = torch.where(free, 0.0, torch.where(sliding, scale * outward, cone))
        coeff = torch.cat((jar[:, :eq], proj.flatten(1).unsqueeze(-1)), dim=1) * weights
        gap = tissue[:, :, n:] - L @ a
        r = (
            mass @ a
            - negative_bias
            + B.mT @ coeff
            - direction.mT @ (K_N_M * gap.relu())
        )
        if prefix is not None and iteration == 3:
            residual, code = contact_residual(J, rhs, a, lam, dt, r, status)
            prefix.append((a.squeeze(-1), None, residual.squeeze(-1), code))
        if iteration == corrections:
            break
        if (
            early_exit
            and unilateral is not None
            and ids is None
            and iteration in (3, 5, 7)
        ):
            # On the retry path stop only when the full Newton equation
            # and complementary reactions have already converged.
            slack = ((J @ a).squeeze(-1) - rhs) * dt**2
            ok = (
                (lam >= -1e-10)
                & (slack >= -1e-12)
                & ((lam <= 1e-10) | (slack.abs() <= 1e-12))
            )
            if (ok.all() & ((r - J.mT @ lam.unsqueeze(-1)).abs().max() < 1e-11)).item():
                break
        # Replace the sticking stiffness by the derivative of the cone projection.
        radial = (unit.unsqueeze(-2) @ tangents).squeeze(-2)
        q = radial - normal
        side = unit[:, :, 0:1] * tangents[:, :, 1] - unit[:, :, 1:] * tangents[:, :, 0]
        w = weights[:, eq::3]
        subtract = ((free | sliding) * w).expand(-1, -1, 3).reshape(len(data), -1, 1)
        H = base - B[:, eq:].mT @ (subtract * B[:, eq:])
        H += q.mT @ ((0.5 * w * sliding) * q) + side.mT @ (
            (w * sliding * scale / norm.clamp_min(1e-30)) * side
        )
        elastic = direction.mT @ ((gap > 0) * K_N_M * L)
        if shoulder is not None:
            tangent = H
            H = H + elastic
        else:
            H += elastic
        if unilateral is not None:
            a, lam, info = constrained_step(H, r, a, J, rhs, lam, dt, solve, ids)
        else:
            dx, info = (solve or torch.linalg.solve_ex)(H, r)
            a = a - dx
        status = status | info
    if shoulder is not None:
        shoulder.seed(
            tangent,
            a,
            mass @ a - negative_bias + B.mT @ coeff,
            lam,
            free,
            sliding,
            gap,
            status,
        )
    if regime is not None:
        status = (
            status | ((free != regime[0]) | (sliding != regime[1])).any((1, 2)).int()
        )
    if unilateral is not None:
        if reaction_history is not None:
            reaction_history.append(lam)
        r, status = contact_residual(J, rhs, a, lam, dt, r, status)
    if damping is None:
        return a.squeeze(-1), None, r.squeeze(-1), status
    du, info = torch.linalg.solve_ex(mass + h * damping, mass @ a)
    return a.squeeze(-1), velocity + h * du.squeeze(-1), r.squeeze(-1), status | info


def supported_contacts(d):
    return (
        45 <= d.nefc <= ROWS
        and (d.nefc - 45) % 3 == 0
        and np.all(d.efc_type[:45] == 0)
        and np.all(d.efc_type[45:] == 7)
        and np.all(d.contact.dim == 3)
        and np.all(d.contact.friction[:, :2] == 1)
        and np.all(d.contact.mu == 1)
        and np.all(d.efc_D[45:].reshape(-1, 3) == d.efc_D[45::3, None])
    )


def native_correct(m, d, A, b, B, offset, surface, x):
    """Use the engine's contact Hessian, then leave acceptance to native checks."""
    import mujoco as mj
    from rib_elastic import K_N_M

    if not supported_contacts(d):
        return None
    for _ in range(4):
        mj.mj_constraintUpdate(m, d, B @ x + offset, None, 1)
        r = A @ x + b - B.T @ d.efc_force - surface.reduced(x)
        if np.max(abs(r)) < 1e-9:
            return x
        H = (
            A
            + (
                B.T
                * (
                    d.efc_D
                    * (d.efc_state == mj.mjtConstraintState.mjCNSTRSTATE_QUADRATIC)
                )
            )
            @ B
        )
        for i in np.flatnonzero(
            d.efc_state[45::3] == mj.mjtConstraintState.mjCNSTRSTATE_CONE
        ):
            start = 45 + 3 * i
            c = d.contact[i]
            if c.efc_address != start:
                return None
            block = B[start : start + 3]
            H += block.T @ c.H[:9].reshape(3, 3) @ block
        active = surface.y > surface.L @ x
        H += K_N_M * surface.G[active].T @ surface.L[active]
        try:
            x = x - np.linalg.solve(H, r)
        except np.linalg.LinAlgError:
            return None
    return x
