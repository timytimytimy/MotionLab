"""Directional static capacity certificate in the preserved shoulder chart."""

import sys
from pathlib import Path

import numpy as np
from body_variant import AC, GH, SC
from joint_start import Joint, solve
from scipy.optimize import linprog
from shoulder_seed import Transfer, native, save


def separator(M, target):
    # Max virtual work of target subject to nonpositive work of every pull.
    norms = np.linalg.norm(M, axis=0)
    active = norms > 1e-12
    unit = M[:, active] / norms[active]
    n = len(target)
    result = linprog(
        np.r_[-target, target],
        A_ub=np.vstack([np.column_stack([unit.T, -unit.T]), np.ones(2 * n)]),
        b_ub=np.r_[np.zeros(unit.shape[1]), 1.0],
        bounds=(0, None),
        method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    w = result.x[:n] - result.x[n:]
    leak = np.max(w @ unit, initial=0)
    if leak > 1e-8 or np.linalg.norm(w, 1) > 1 + 1e-8:
        raise ValueError("certificate tolerance")
    # Recheck original columns including floating-point cancellation noise.
    return w, leak, np.max(w @ M, initial=0)


def peak_factor(M, rhs, capacity):
    # Smallest shared multiplier on measured available forces. Diagnostic only.
    scale = M * capacity
    k = np.linalg.norm(M, axis=0) > 1e-12
    N = int(k.sum())
    sol = linprog(
        np.r_[np.zeros(N), 1.0],
        A_ub=np.column_stack([np.eye(N), -np.ones(N)]),
        b_ub=np.zeros(N),
        A_eq=np.column_stack([scale[:, k], np.zeros(len(rhs))]),
        b_eq=rhs,
        bounds=(0, None),
        method="highs",
    )
    if sol.status == 2:
        return None
    if not sol.success or np.linalg.norm(scale[:, k] @ sol.x[:-1] - rhs) > 1e-6:
        raise ValueError(sol.message)
    return sol.fun


class Audit(Joint):
    def audit(self, A, lo, hi, target, names, axes, lengths):
        self.budget = []
        self.rows = []
        self.cones = []
        for side in "rl":
            for keys in [SC + AC, SC + AC + GH]:
                ids = [axes.index(k + "_" + side) for k in keys]
                for n in (416, 436):
                    M = A[ids, :n]
                    for floor in (False, True):
                        rhs = target[ids] - M @ lo[:n] if floor else target[ids]
                        w, leak, raw = separator(M, rhs)
                        # Weak dual bound retains even roundoff-sized moment arms.
                        bound = w @ rhs - raw * sum(hi[:n])
                        factor = peak_factor(
                            M, rhs, hi[:n] - lo[:n] if floor else hi[:n]
                        )
                        if factor is not None and bound > 1e-6 and factor <= 1:
                            raise ValueError("contradictory witnesses")
                        self.cones.append(
                            dict(
                                deg=self.deg,
                                side=side,
                                axes=len(ids),
                                count=n,
                                floor=int(floor),
                                peak=factor,
                                rank=np.linalg.matrix_rank(M),
                                gap_Nm=w @ rhs,
                                leak=leak,
                                raw_m=raw,
                                bounded_gap_Nm=bound,
                                **{
                                    k: v
                                    for k, v in zip(
                                        SC + AC + GH, np.pad(w, (0, 8 - len(w)))
                                    )
                                },
                            )
                        )
        for n in (416, 436):
            M = A[:, :n]
            _, cost, err, bound, x = solve(M, lo[:n], hi[:n], target)
            norm = np.linalg.norm(err)
            dual = err / norm if norm > 1e-10 else np.zeros_like(err)
            baseline = (dual @ M) * lo[:n]
            demand = -dual @ target
            saving = np.minimum(0, cost)
            if abs(norm - (baseline.sum() + demand + saving.sum())) > 1e-6:
                raise ValueError("unclosed")
            self.budget.append(
                dict(
                    deg=self.deg,
                    count=n,
                    norm=norm,
                    baseline=baseline.sum(),
                    external=demand,
                    available=-saving.sum(),
                    bound=bound,
                )
            )
            for i, name in enumerate(names[:n]):
                self.rows.append(
                    dict(
                        deg=self.deg,
                        count=n,
                        name=name,
                        length_m=lengths[i],
                        floor_N=lo[i],
                        max_N=hi[i],
                        floor_Nm=baseline[i],
                        gain_Nm=cost[i],
                        fraction=x[i],
                    )
                )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    totals = []
    details = []
    cones = []
    for deg in (15, 5, 30, 45, 60, 90):
        q = Audit(folder)
        q.deg = deg
        native(
            folder,
            sys.argv[2],
            1,
            "elliptic",
            0,
            q,
            joint_start=True,
            initial_pose=Transfer(folder, deg, "source"),
            preserve_chart=True,
        )
        cones.extend(q.cones)
        save(Path(sys.argv[3]), "cone", cones)
        totals.extend(q.budget)
        details.extend(
            row for row in q.rows if row["deg"] == 15 and row["count"] == 436
        )
        save(Path(sys.argv[3]), "capacity", totals)
        save(Path(sys.argv[3]), "direction", details)
