"""Redistribute upper-limb forces at initial contact without prescribed contact forces."""

import numpy as np
from body_variant import AC, SC
from scipy.optimize import linprog
from trc_digits import groups
from trc_realize import invert
from upper_reach import JOINTS


def solve(M, rhs, baseline):
    n = M.shape[1]
    J = np.vstack((M, -M))
    b = np.r_[rhs, -rhs]
    phase = linprog(
        np.r_[np.zeros(n), 1.0],
        A_ub=np.c_[J, -np.ones(len(b))],
        b_ub=b,
        bounds=[(0.0, 1.0)] * n + [(0, None)],
        method="highs",
    )
    if not phase.success:
        raise ValueError(phase.message)
    pos, neg = np.split(phase.ineqlin.marginals, 2)
    w = pos - neg
    dual = w @ rhs - np.maximum(w @ M, 0.0).sum()
    if abs(dual - phase.fun) > 1e-6 or sum(abs(w)) > 1 + 1e-7:
        raise ValueError("dual")
    I = np.eye(n)
    refine = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=np.block([[J, np.zeros_like(J)], [I, -I], [-I, -I]]),
        b_ub=np.r_[b + phase.fun, baseline, -baseline],
        bounds=(0.0, 1.0),
        method="highs",
    )
    if not refine.success:
        raise ValueError(refine.message)
    return refine.x[:n].clip(0.0, 1.0), phase.fun, w


def redistribute(r, act, initial):
    names = [j + "_" + s for s in "rl" for j in [*SC, *AC, *JOINTS]]
    rows = np.concatenate(
        [[6 + r.names.index(n) for n in names], *[g[0] for g in groups(r)]]
    )
    if len(set(rows)) != 64:
        raise ValueError("axes")
    r.endpoint()
    ids = np.flatnonzero(np.any(r.M[rows] != 0, axis=0))
    if np.any((ids >= 380) & (ids < 420)):
        raise ValueError("lumbar")
    C = r.C[rows]
    M = r.M[rows][:, ids]
    base = initial.copy()
    base[ids] = r.low[ids]
    rhs = r.rhs[rows] - C @ base
    fraction = (initial[ids] - r.low[ids]) / (r.high[ids] - r.low[ids])
    if min(fraction) < -1e-6 or max(fraction) > 1 + 1e-6:
        raise ValueError("baseline")
    mode = getattr(r, "recruitment", None)
    support = np.zeros(len(rows))
    if mode == "loaded":
        expected, x, support, val = r.static_solution
        if not np.array_equal(ids, expected) or support.shape != rhs.shape:
            raise ValueError("static projection")
        w = None
    elif mode:
        from trc_priorities import allocate

        x, val, w = allocate(M, rhs, fraction.clip(0.0, 1.0), mode)
    else:
        x, val, w = solve(M, rhs, fraction.clip(0.0, 1.0))

    def forces(u):
        v = act.copy()
        v[ids] = u
        return r.force(v, lambda _: initial[380:420])[ids]

    updated = act.copy()
    target = r.low[ids] + x * (r.high[ids] - r.low[ids])
    updated[ids], _ = invert(
        forces, r.start[ids], r.end[ids], target, r.low[ids], r.high[ids]
    )
    actual = r.force(updated, lambda _: initial[380:420])
    before = C @ initial + support - r.rhs[rows]
    after = C @ actual + support - r.rhs[rows]
    if abs(max(abs(after)) - val) > 1e-6:
        raise ValueError("recruitment")
    wrist = [names.index("flexion_" + s) for s in "lr"]
    audit = {
        "channels": len(ids),
        "changed": int(sum(abs(act - updated) > 1e-6)),
        "upper_before_Nm": max(abs(before)),
        "upper_after_Nm": max(abs(after)),
        "wrist_before_Nm": max(abs(before[wrist])),
        "wrist_after_Nm": max(abs(after[wrist])),
        "dual_Nm": val,
        "witness": " ".join(
            r.names[rows[i] - 6]
            for i in (np.flatnonzero(abs(w) > 1e-7) if w is not None else [])
        ),
    }
    if mode:
        del audit["dual_Nm"], audit["witness"]
        audit.update(
            method=mode,
            digit_Nm=max(abs(after[24:])),
            distal_Nm=max(abs(after[np.r_[10:12, 22:64]])),
            sum_Nm=sum(abs(after)),
        )
    return updated, actual, audit
