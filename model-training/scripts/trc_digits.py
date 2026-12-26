"""Simultaneous independent-digit search over documented coordinate ranges."""

import numpy as np
from scipy.optimize import linprog
from scipy.stats import qmc


def groups(r):
    for side in "lr":
        for k in range(1, 6):
            starts = (
                ("cmc_", "mp_", "ip_") if k == 1 else (f"mcp{k}_", f"pm{k}_", f"md{k}_")
            )
            ns = [n for n in r.names if n.endswith("_" + side) and n.startswith(starts)]
            if len(ns) != 4:
                raise ValueError("finger axes")
            yield (
                np.array([r.names.index(n) + 6 for n in ns]),
                np.array([r.idx[n] for n in ns]),
                np.array([r.m.joint(n).range for n in ns]),
            )


def search(r, q, count=128):
    groups10 = list(groups(r))
    best = [None] * 10
    score = np.full(10, np.inf)
    hits = np.zeros(10, int)
    baseline = np.zeros(10, int)
    samples = qmc.Sobol(4, scramble=False).random_base2(int(np.log2(count)))
    for pt in samples[1:]:
        y = q.copy()
        for _, ids, bounds in groups10:
            y[ids] = bounds[:, 0] + pt * (bounds[:, 1] - bounds[:, 0])
        r.forward(y)
        r.endpoint()
        used = set()
        for k, (rows, ids, bounds) in enumerate(groups10):
            A = r.M[rows]
            cols = np.flatnonzero(abs(A).max(axis=0) > 1e-10)
            if set(cols) & used:
                raise ValueError("shared tendon")
            used.update(cols)
            if k in [0, 5]:
                host = cols[cols < 420]
                old = r.rhs[rows] - r.C[rows, :420] @ r.low[:420]
                b = linprog(
                    np.zeros(len(host)),
                    A_eq=A[:, host],
                    b_eq=old,
                    bounds=(0, 1),
                    method="highs",
                )
                if b.success and max(abs(A[:, host] @ b.x - old)) <= 1e-6:
                    baseline[k] += 1
            f = linprog(
                np.zeros(len(cols)),
                A_eq=A[:, cols],
                b_eq=r.target[rows],
                bounds=(0, 1),
                method="highs",
            )
            if not f.success:
                continue
            if max(abs(A[:, cols] @ f.x - r.target[rows])) > 1e-6:
                raise ValueError("residual")
            hits[k] += 1
            distance = np.linalg.norm(y[ids] - q[ids])
            if distance < score[k]:
                best[k] = y[ids].copy()
                score[k] = distance
    print("digit feasible counts", hits, score, flush=True)
    z = q.copy()
    for k, (_, ids, bounds) in enumerate(groups10):
        if best[k] is None:
            raise ValueError(("no finite digit seed", k))
        z[ids] = best[k]
    return z, hits, baseline
