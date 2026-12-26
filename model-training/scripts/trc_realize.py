"""Re-evaluate simultaneous static forces with the original nonlinear models."""

import gc
import sys
from pathlib import Path

import numpy as np
import opensim as os
from native_report import save
from scipy.optimize import linprog
from trc_swap import Captured, Swap, collect, mapping, probe


def invert(fn, start, end, target, low, high):
    if (
        not np.isfinite([start, end, target, low, high]).all()
        or np.any(start > end)
        or np.any(target < np.minimum(low, high) - 1e-7)
        or np.any(target > np.maximum(low, high) + 1e-7)
    ):
        raise ValueError("bracket")
    a, b = start.copy(), end.copy()
    for _ in range(36):
        mid = (a + b) * 0.5
        v = fn(mid)
        if not np.isfinite(v).all():
            raise ValueError("nonfinite force")
        mask = (v < target) == (high >= low)
        a = np.where(mask, mid, a)
        b = np.where(mask, b, mid)
    act = np.where(target == low, start, np.where(target == high, end, (a + b) * 0.5))
    result = fn(act)
    if not np.isfinite(result).all() or max(abs(result - target)) > 1e-6:
        i = int(np.argmax(abs(result - target)))
        raise ValueError(("force", i, result[i], target[i], act[i], low[i], high[i]))
    return act, result


def solve(G, C, l, h, rhs, indices):
    J = np.column_stack([G, np.vstack([np.zeros((6, len(l))), C * (h - l)])])
    eq = np.r_[np.arange(6), 6 + indices]
    fixed = np.ones(len(rhs))
    fixed[eq] = 0
    n = G.shape[1]
    result = linprog(
        np.r_[np.zeros(J.shape[1]), 1.0],
        A_ub=np.vstack([np.c_[J, -fixed], np.c_[-J, -fixed]]),
        b_ub=np.r_[rhs, -rhs],
        bounds=[(0, None)] * n + [(0, 1)] * len(l) + [(0, None)],
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    return result.x[:n], l + (h - l) * result.x[n:-1], result.fun


class Replay(Swap):
    def bind_force(self, fn, start, end):
        self.fn = fn
        self.bounds = start, end

    def replay(self, G, C, l, h, keep, axes, val):
        s, t = self.bounds

        def combined(u):
            x = s.copy()
            x[keep] = u[:-40]
            return np.r_[self.fn(x)[keep], self.donor(u[-40:])]

        start = np.r_[s[keep], np.ones(40) * 0.01]
        end = np.r_[t[keep], np.ones(40)]
        np.testing.assert_allclose(combined(start), l, atol=1e-6, rtol=0)
        np.testing.assert_allclose(combined(end), h, atol=1e-6, rtol=0)
        ids = np.array(
            [
                i
                for i, n in enumerate(axes)
                if n in mapping("torso")[0]
                or n.startswith(("hip_", "knee_", "ankle_", "subtalar_", "mtp_"))
            ]
        )
        if len(ids) != 20:
            raise ValueError("axes")
        rhs = self.gravity - self.passive
        contacts, wanted, obj = solve(G, C, l, h, rhs - np.r_[np.zeros(6), C @ l], ids)
        act, actual = invert(combined, start, end, wanted, l, h)
        residual = G @ contacts + np.r_[np.zeros(6), C @ actual] - rhs
        self.result = {
            "count": len(act),
            "min_activation": min(act),
            "max_activation": max(act),
            "max_force_error_N": max(abs(actual - wanted)),
            "root_error": max(abs(residual[:6])),
            "trunk_legs_Nm": max(abs(residual[6 + ids])),
            "all_linear_Nm": val,
            "all_constrained_Nm": obj,
            "all_realized_Nm": max(abs(residual[6:])),
            "worst_axis": axes[np.argmax(abs(residual[6:]))],
        }
        print(self.result, flush=True)


def attach(store, f, model, state, muscles):
    initial = os.State(state)

    def evaluate(act):
        s = os.State(initial)
        for a, u in zip(muscles, act, strict=True):
            a.setActivation(s, float(u))
        model.equilibrateMuscles(s)
        model.realizeDynamics(s)
        return np.array([a.getTendonForce(s) for a in muscles])

    store[f] = evaluate


if __name__ == "__main__":
    folder, lib, source, dest = map(Path, sys.argv[1:])
    store = {}
    bank = collect(folder, source, lambda *args: attach(store, *args))
    rows = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Replay()
        audit.low = bank[f, 0]
        audit.high = bank[f, 1]
        audit.donor = store[f]
        try:
            probe(folder, str(lib), source / f"dev01_{i}.npz", f, 0.5, audit=audit)
        except Captured:
            rows.append(dict(frame=f, **audit.result))
            del audit.fn, audit
            gc.collect()
        else:
            raise RuntimeError("missing probe")
    save(dest, "realized", rows)
