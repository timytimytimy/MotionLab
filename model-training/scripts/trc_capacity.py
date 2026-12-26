"""Static torque feasibility in the same stance. Never apply optimized contact forces."""

import sys
from pathlib import Path

import numpy as np
from knee_support import Audit
from native_report import save
from scipy.optimize import linprog
from trc_native import Load, probe


def capacity(G, M, rhs, *, witness=None):
    # Top 6 root equations exact; minimize worst absolute joint residual.
    n, k = G.shape[1], M.shape[1]
    J = np.column_stack([G, M])
    constraints = np.vstack([J[6:], -J[6:]])
    obj = np.r_[np.zeros(k + n), 1.0]
    result = linprog(
        obj,
        A_ub=np.c_[constraints, -np.ones(len(constraints))],
        b_ub=np.r_[rhs[6:], -rhs[6:]],
        A_eq=np.c_[J[:6], np.zeros(6)],
        b_eq=rhs[:6],
        bounds=[(0, None)] * n + [(0, 1)] * k + [(0, None)],
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    residual = J @ result.x[:-1] - rhs
    error = np.max(abs(residual[6:]))
    if np.max(abs(residual[:6])) > 1e-6 or abs(result.fun - error) > 1e-6:
        raise ValueError("unverified balance")
    if witness is not None:
        pos, neg = np.split(result.ineqlin.marginals, 2)
        w = np.r_[result.eqlin.marginals, pos - neg]
        if max(w @ G) > 1e-7 or np.linalg.norm(w[6:], 1) > 1 + 1e-7:
            raise ValueError("unverified dual")
        bound = w @ rhs - np.maximum(w @ M, 0).sum()
        if abs(bound - error) > 1e-6:
            raise ValueError("duality gap")
        witness(w, bound)
    return error, int(np.argmax(abs(residual[6:])))


class Captured(Exception):
    pass


class Static(Load):
    def support(self, *args):
        super().support(*args)
        Audit.support(self, *args)

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        if len(names) != 438:
            raise ValueError("controls")
        rhs = self.gravity - self.passive - np.r_[np.zeros(6), A @ lo]
        M = np.vstack([np.zeros((6, len(lo))), A * (hi - lo)])
        self.rows = []
        self.evidence = []

        def record(w, bound):
            for j, name in enumerate(axes):
                if abs(w[6 + j]) > 1e-8:
                    self.evidence.append(
                        {
                            "axis": name,
                            "coefficient": w[6 + j],
                            "gravity": self.gravity[6 + j],
                            "passive": self.passive[6 + j],
                            "muscle_min": (A @ lo)[j],
                            "bound": bound,
                        }
                    )

        for label, idx in [
            (
                "legs",
                [
                    j
                    for j, n in enumerate(axes)
                    if n.startswith(("hip_", "knee_", "ankle_", "subtalar_", "mtp_"))
                ],
            ),
            ("all", list(range(len(axes)))),
        ]:
            if label == "legs" and len(idx) != 14:
                raise ValueError("leg axes")
            take = np.r_[np.arange(6), np.array(idx) + 6]
            for shape, G in [
                ("normal", self.G),
                ("inner", self.inside),
                ("outer", self.Q),
            ]:
                error, worst = capacity(
                    G[take],
                    M[take],
                    rhs[take],
                    witness=record if label == "all" and shape == "outer" else None,
                )
                self.rows.append(
                    {
                        "group": label,
                        "cone": shape,
                        "max_error_Nm": error,
                        "one_peak_axis": axes[idx[worst]],
                    }
                )
        raise Captured()


if __name__ == "__main__":
    folder, lib, src, dest = sys.argv[1:]
    rows = []
    evidence = []
    for i, frame in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Static()
        try:
            probe(
                Path(folder), lib, Path(src) / f"dev01_{i}.npz", frame, 0.5, audit=audit
            )
        except ValueError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][0] != "not balanced":
                raise
            print("root rejected", frame, flush=True)
            continue
        except Captured:
            evidence.extend([dict(rep=i, frame=frame, **row) for row in audit.evidence])
            rows.extend([dict(rep=i, frame=frame, **row) for row in audit.rows])
        else:
            raise RuntimeError("expected static interception")
    save(Path(dest), "capacity", rows)
    save(Path(dest), "witness", evidence)
