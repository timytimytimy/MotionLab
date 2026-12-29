"""Shared short-horizon physical muscle optimization, training only."""

import numpy as np
from motionlab.body.physics import mj
from motionlab.data.branch_response import Output
from motionlab.data.search import initial
from motionlab.infra.native_batch import NativeBatch


def lift(base, axes, wanted, steps=12):
    """Least-norm excitation change in the legal box by dual gradient steps."""
    trial = wanted.copy()
    for _ in range(steps):
        residual = (base + trial @ axes.T).clip(0, 1) - base
        trial += wanted - residual @ axes - 0.003 * trial
    return (base + trial @ axes.T).clip(0, 1)


class Bundle:
    def __init__(self, model, reference, horizon, *, task_cost=False, goal=400.0):
        self.out = Output(model)
        self.ref = reference
        self.horizon = horizon
        self.size = len(self.out.a.idx)
        self.c = self.out.com
        self.lo, self.hi = model.jnt_range[self.out.a.idx].T
        self.denom = np.r_[
            [0.024] * 3,
            [0.037] * 4,
            [0.090] * self.size,
            [1.3] * len(self.out.vi),
            0.006,
            0.006,
            0.0019,
            0.041,
            0.035,
            0.050,
            [0.006] * 12,
            0.005,
            0.005,
        ]
        self.count = len(reference["ticks"])
        self.task_cost = task_cost
        self.extent = (goal + 4.0) / 1000.0
        self.adaptation = None

    def cost(self, dy, late):
        c = self.c
        features = dy / self.denom
        if late:
            features = features.copy()
            features[..., self.out.joints] *= 5
        projected = (dy[..., c : c + 2] + 0.26 * dy[..., c + 3 : c + 5]) / 0.003
        return np.concatenate([features, projected], axis=-1)

    def matrices(self, i, initial_offset):
        h = min(self.horizon, self.count - i)
        # Rows are changes of excitation and columns are predicted features.
        targets = []
        response = []
        for k in range(h):
            t = i + k + 1
            ref = self.ref["values"][t]
            shift = initial_offset.copy()
            depth = self.ref["values"][0, self.c + 2] - ref[self.c + 2]
            shift[:, self.out.hip :] *= 1 - depth / self.extent
            if self.adaptation is not None:
                shift = self.adaptation[:, t].copy()
            if self.task_cost:
                # Weight proximity to the centre of the depth scoring
                # band at the turn, retaining the same pass criteria.
                progress = np.clip(depth / self.extent, 0.0, 1.0)
                shift[:, self.c + 2] += 0.0013 * progress**4
            targets.append(ref + shift)
            g = np.zeros((self.size * h, len(ref)))
            for j in range(k + 1):
                g[j * self.size : (j + 1) * self.size] = self.ref["J"][i + j, k - j]
            response.append(g)
        return np.stack(targets, 1), np.stack(response, 1)

    def delta(self, G, error, pos, late, reg):
        n = len(pos)
        J = self.cost(G, late).reshape(len(G), -1)
        r = self.cost(error, late).reshape(n, -1)
        normal = J @ J.T + np.eye(len(J)) * reg
        grad = r @ J.T
        step = -np.linalg.solve(normal, grad.T).T
        if self.task_cost:
            # A smooth loss on the training branches only. The evaluator
            # and simulator always use the actual model limits.
            feature = np.r_[np.arange(self.out.hip, self.out.hip + 2), self.c + 2]
            g = (G[:, :, feature] / np.array([0.0025, 0.0025, 0.0009])).reshape(
                len(G), -1
            )
            v = (error[:, :, feature] / np.array([0.0025, 0.0025, 0.0009])).reshape(
                n, -1
            )
            normal += g @ g.T
            grad += v @ g.T
            step = -np.linalg.solve(normal, grad.T).T
        guard = 0.042 if self.task_cost else 0.021
        lower, upper = self.lo + guard, self.hi - guard
        j = G[:, :, self.out.joints].reshape(len(G), -1)
        q = pos[:, :, self.out.joints]
        y = q + (step @ j).reshape(q.shape)
        flags = (y < lower) | (y > upper)
        for lane in np.flatnonzero(flags.any((1, 2))):
            a = flags[lane].ravel()
            clip = y[lane].clip(lower, upper)
            g = j[:, a] / 0.005
            v = (q[lane] - clip).ravel()[a] / 0.005
            step[lane] = -np.linalg.solve(normal + g @ g.T, grad[lane] + g @ v)
        return step.reshape(n, -1, self.size)

    def learn(
        self, models, states, threads, iterations, rate, reg, printer, student=None
    ):
        n = len(models)
        ds = [initial(m, x) for m, x in zip(models, states, strict=True)]
        forks = [mj.MjData(m) for m in models]
        steps = 0
        ref = self.ref
        if self.adaptation is not None and (
            self.adaptation.shape != (n, self.count + 1, ref["values"].shape[1])
            or not np.isfinite(self.adaptation).all()
        ):
            raise ValueError("Reference shift has the wrong time or body layout")
        pool = NativeBatch(
            models[0], ds, threads, models=models, clearance_ids=self.out.a.idx
        )
        trial = NativeBatch(models[0], forks, threads, models=models)
        anchor = self.out(ds)
        change = anchor - ref["values"][0]
        U = ref["u"]
        Z = ref["axes"]
        seq = np.repeat(U[None], n, 0)
        valid = np.ones(n, dtype=bool)
        prefix = np.zeros(n, dtype=int)
        try:
            for i in range(self.count):
                if not valid.any():
                    break
                target, g = self.matrices(i, change)
                h = target.shape[1]
                for _ in range(iterations):
                    for d, f, m in zip(ds, forks, models, strict=True):
                        mj.mj_copyData(f, m, d)
                    y = []
                    for k in range(h):
                        u = seq[:, i + k]
                        for tick in range(ref["ticks"][i + k]):
                            trial.integrate(u, active=valid)
                            steps += int(valid.sum())
                        y.append(self.out(forks))
                    y = np.stack(y, 1)
                    delta = self.delta(g, y - target, y, i >= 92, reg)
                    for k in range(h):
                        a = seq[:, i + k]
                        seq[:, i + k] = lift(a, Z[i + k], rate * delta[:, k])
                if student is not None:
                    actual = np.stack([np.r_[d.qpos, d.qvel, d.act] for d in ds])
                    seq[:, i] = student.update(i, actual, seq[:, i], valid)
                for _ in range(ref["ticks"][i]):
                    f = pool.integrate(seq[:, i], active=valid)
                    steps += int(valid.sum())
                    output = self.out(ds)
                    shift = output - anchor
                    foot = shift[:, self.out.foot : self.out.hip].reshape(n, 4, 3)
                    valid &= (
                        np.array([d.xpos[self.out.a.head, 2] >= 0.70 for d in ds])
                        & (pool.margin >= 0)
                        & (f[:, :, :2].min((1, 2)) > 0)
                        & (f[:, :, 2].max(1) < 1)
                        & (abs(shift[:, self.c : self.c + 2]).max(1) < 0.03)
                        & (np.linalg.norm(foot[:, :, :2], axis=2).max(1) < 0.03)
                    )
                    prefix += valid.astype(int)
                printer(i, steps * 5, valid, prefix, output, anchor)
        finally:
            trial.close()
            pool.close()
        return seq, steps * 5, prefix


def search_windows(world, *, batch=None, iterations=3, rate=0.5, reg=12.0, warm=None):
    """Retarget measured muscle responses across independent subjects.

    The optional device only predicts the local change. Ground-truth state
    advances through the native path in either case. Final eligibility must
    be evaluated independently with the full action sequence.
    """
    task = world.task
    ref = task.ref
    n = len(world.ds)
    shift = world.baseline - ref["values"][0]
    seq = np.repeat(ref["u"][:, None], n, axis=1)
    if warm is not None:
        if (
            warm.shape != seq.shape
            or not np.isfinite(warm).all()
            or np.any((warm < 0) | (warm > 1))
        ):
            raise ValueError("Invalid initial excitation sequences")
        seq[:] = warm
    if not n or iterations < 1 or reg <= 0 or not 0 < rate <= 1:
        raise ValueError("Invalid optimization request")
    stats = dict(accepted_ticks=0, forecast_steps=0, dispatched_steps=0)
    for t in range(task.count):
        if not np.any(world.valid):
            break
        target, g = task.matrices(t, shift)
        length = g.shape[1]
        tape = seq[t : t + length]
        ticks = ref["ticks"][t : t + length]
        live = np.flatnonzero(world.valid)
        for _ in range(iterations):
            if batch is None:
                prediction, _ = world.forecast(tape, t)
                dispatched = len(live)
            else:
                predicted, _ = batch.evaluate(world.ds, tape[:, None], ticks)
                prediction = predicted[0].cpu().numpy().astype(np.float64)
                dispatched = n
            stats["forecast_steps"] += len(live) * int(sum(ticks)) * 5
            stats["dispatched_steps"] += dispatched * int(sum(ticks)) * 5
            y = prediction[live]
            if not np.isfinite(y).all():
                raise FloatingPointError("Nonfinite branch prediction")
            d = task.delta(g, y - target[live], y, t >= 92, reg)
            for k in range(length):
                tape[k, live] = lift(tape[k, live], ref["axes"][t + k], rate * d[:, k])
        world.advance(tape[0], t)
    stats["accepted_ticks"] = int(world.prefix.sum())
    return seq, stats
