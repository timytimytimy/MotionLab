"""Directional coverage over independent coordinates, including active-force availability."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import Body, arms
from scipy.optimize import linprog


def isolated(A, i, bounds=(0, 1)):
    active = np.any(abs(A) > 1e-10, axis=1)
    active[i] = False
    out = []
    for sign in (-1, 1):
        res = linprog(
            -sign * A[i],
            A_eq=A[active],
            b_eq=np.zeros(sum(active)),
            bounds=bounds,
            method="highs",
        )
        if not res.success:
            raise RuntimeError(res.message)
        out.append(-res.fun)
    return out


def scan(folder, lib, free):
    b = Body(folder, lib, free)
    m = b.m
    d = mj.MjData(m)
    rng = np.random.default_rng(140)
    names = b.ex.names
    lo, hi = b.ranges.T
    start = np.array(list(b.initial.values()))

    def sample(q):
        B = b.ex.forward(d, dict(zip(names, q)))
        b.routes.apply(m, d)
        R = arms(m, d, B)[b.ids].T
        L = d.actuator_length[b.ids].copy()
        low, high = [b.equilibrate(L, x)[1] for x in (0.0, 1.0)]
        return R, R * np.maximum(0.0, high - low), np.sum(high < low - 1e-6)

    r0, a0, bad0 = sample(start)
    poses = [
        sample(lo + (hi - lo) * x) for x in rng.uniform(0.15, 0.85, (32, len(names)))
    ]
    for i, name in enumerate(names):
        tests = []
        for f in (0.1, 0.3, 0.5, 0.7, 0.9):
            q = start.copy()
            q[i] = lo[i] + f * (hi[i] - lo[i])
            tests.append(sample(q))
        R, A, bad = zip((r0, a0, bad0), *tests, *poses)
        g = np.array([v[i] for v in R])
        t = np.array([v[i] for v in A])
        neg, pos = isolated(a0, i)
        midneg, midpos = isolated(a0, i, (-0.5, 0.5))
        row = dict(
            axis=name,
            lo=lo[i],
            hi=hi[i],
            count=len(g),
            nonmonotone_max=max(bad),
            iso_neg=neg,
            iso_pos=pos,
            mid_neg=midneg,
            mid_pos=midpos,
        )
        for k, sign in [("neg", -1), ("pos", 1)]:
            mask = sign * g > 1e-8
            cap = np.maximum(sign * t, 0.0).sum(axis=1)
            row.update(
                {
                    k + "_start": sum(mask[0]),
                    k + "_axis_missing": sum(~mask[:6].any(axis=1)),
                    k + "_missing": sum(~mask.any(axis=1)),
                    k + "_active_missing": sum(cap < 1e-6),
                    k + "_start_Nm": cap[0],
                    k + "_best_Nm": max(cap),
                    k + "_paths": " ".join(np.array(b.case.names)[mask.any(axis=0)]),
                }
            )
        yield row


if __name__ == "__main__":
    data = list(scan(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "free"))
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    for row in data:
        w.writerow(
            {k: format(v, ".8g") if isinstance(v, float) else v for k, v in row.items()}
        )
