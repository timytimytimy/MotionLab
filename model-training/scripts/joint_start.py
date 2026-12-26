"""One static allocation across 436 or 438 muscles with identical supports. No feedback."""

import json
import sys
from pathlib import Path

import numpy as np
from body_rollout import arms
from native_report import save
from native_shoulder import Bank, Extra, native
from scipy.optimize import lsq_linear


def solve(A, low, high, target):
    matrix = A * (high - low)
    fit = lsq_linear(
        matrix, target - A @ low, method="bvls", bounds=(0, 1), max_iter=1500
    )
    if not fit.success:
        raise RuntimeError("BVLS failed")
    residual = fit.fun
    norm = np.linalg.norm(residual)
    dual = residual / norm if norm > 1e-10 else np.zeros(len(target))
    cost = dual @ matrix
    bound = dual @ (A @ low - target) + np.minimum(cost, 0).sum()
    if bound > norm + 1e-7:
        raise ValueError("dual")
    return low + fit.x * (high - low), cost, residual, bound, fit.x


def reserve(matrix, x):
    from scipy.optimize import linprog

    n = len(x)
    sol = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=np.column_stack([np.eye(n), -np.ones(n)]),
        b_ub=np.zeros(n),
        A_eq=np.column_stack([matrix, np.zeros(matrix.shape[0])]),
        b_eq=matrix @ x,
        bounds=(0, 1),
        method="highs",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.x[:-1]
    if np.max(abs(matrix @ (y - x))) > 1e-6:
        raise ValueError("torque mismatch")
    return y


def economical(matrix, x):
    import clarabel as cl
    from body_rollout import cone_step

    n = len(x)
    eye = np.eye(n)
    y, _ = cone_step(
        eye,
        np.zeros(n),
        np.vstack([-matrix, eye, -eye]),
        np.r_[matrix @ x, np.zeros(n), np.ones(n)],
        [cl.ZeroConeT(matrix.shape[0]), cl.NonnegativeConeT(2 * n)],
    )
    if min(y) < -1e-7 or max(y) > 1 + 1e-7:
        raise ValueError("bounds")
    y = np.clip(y, 0, 1)
    if np.max(abs(matrix @ (y - x))) > 1e-6:
        raise ValueError("torque mismatch")
    return y


class Joint(Extra):
    include_levator = False

    def add(self, s):
        if not self.include_levator:
            return super().add(s)
        from chain_audit import cables

        paths = cables(s, self.folder, complete=True)
        self.forces.update((k, v) for k, v in paths.items() if "Levator" not in k)
        self.forces.update((k, v) for k, v in paths.items() if "Levator" in k)
        if list(self.forces)[-2:] != [
            "probe_LevatorScapulae_r",
            "probe_LevatorScapulae_l",
        ]:
            raise ValueError("unexpected extension")

    economy = False
    balanced = False

    def recruit_all(self, b, m, d, P, ex, L):
        self.ids = [m.tendon(n).id for n in self.forces]
        labels = list(self.forces)
        count = 416 + len(labels)
        if count not in (436, 438):
            raise ValueError("shoulder layout")
        extra_lengths = d.ten_length[self.ids].copy()
        for side in "rl":
            ix = np.array([i for i, n in enumerate(labels) if n.endswith("_" + side)])
            bank = Bank(self.folder, [labels[i][6:-2] for i in ix])
            if bank.verify() > 1e-4:
                raise ValueError("bank")
            self.banks.append((ix, bank))

        def evaluate(act):
            out = np.empty(count)
            out[:416] = b.equilibrate(L, act[:416])[1]
            for ix, bank in self.banks:
                out[416 + ix] = bank.forces(extra_lengths[ix], act[416 + ix])[:, 0]
            return out

        start = np.r_[np.zeros(416), np.full(len(labels), 0.01)]
        end = np.ones(count)
        lo, hi = evaluate(start), evaluate(end)
        A = np.vstack([arms(m, d, P)[b.ids], self.matrix(m, d) @ P]).T[6:]
        target = b.support_target(d, P)[6:]
        names = b.case.names + labels
        if hasattr(self, "audit"):
            if hasattr(self.audit, "bind_force"):
                self.audit.bind_force(evaluate, start.copy(), end.copy())
            self.audit(A, lo, hi, target, names, ex.names, np.r_[L, extra_lengths])
            if hasattr(self.audit, "reallocate"):
                target = self.audit.reallocate(target)
        self.summary = []
        self.details = []
        self.axes = []
        for n in (416, count):
            wanted, cost, err, bound, x = solve(A[:, :n], lo[:n], hi[:n], target)
            y = reserve(A[:, :n] * (hi[:n] - lo[:n]), x)
            if self.economy:
                z = economical(A[:, :n] * (hi[:n] - lo[:n]), x)
                wanted = lo[:n] + z * (hi[:n] - lo[:n])
            if self.balanced:
                wanted = lo[:n] + y * (hi[:n] - lo[:n])
            self.summary.append(
                dict(
                    count=n,
                    min_max_fraction=max(y),
                    norm=np.linalg.norm(err),
                    lower_bound=bound,
                    upper=int(sum(x > 0.9999)),
                    forced_upper=int(sum(cost < -1e-6)),
                    negative_gain=int(sum(hi[:n] < lo[:n] - 1e-6)),
                )
            )
            for k, name in enumerate(names[:n]):
                self.details.append(
                    dict(
                        count=n,
                        name=name,
                        alternative=y[k],
                        fraction=x[k],
                        dual_Nm=cost[k],
                        gain_N=hi[k] - lo[k],
                    )
                )
            for name, value in zip(ex.names, err, strict=True):
                self.axes.append(dict(count=n, name=name, residual_Nm=value))
        for _ in range(18):
            mid = (start + end) / 2
            mask = evaluate(mid) < wanted
            start[mask] = mid[mask]
            end[~mask] = mid[~mask]
        act = (start + end) / 2
        actual = evaluate(act)
        self.replay = float(np.linalg.norm(A @ actual - target))
        self.activation = act
        self.codes = act[416:].tolist()
        return act[:416]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    q = Joint(folder)
    q.balanced = sys.argv[5:] == ["--reserve"]
    q.economy = sys.argv[5:] == ["--economy"]
    ms = float(sys.argv[4])
    result = native(folder, sys.argv[2], ms, "elliptic", 500, q, joint_start=True)
    dst = Path(sys.argv[3])
    if ms == 1 and q.balanced:
        for key, data in [
            ("allocation", q.summary),
            ("axes", q.axes),
            ("bounds", q.details),
        ]:
            save(dst, key, data)
    result["max_activation"] = max(q.activation)
    result["replay"] = q.replay
    print(json.dumps(result, allow_nan=False))
