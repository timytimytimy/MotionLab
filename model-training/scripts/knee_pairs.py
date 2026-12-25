"""Exact two-axis projection of the 436-input box via support lines and independent BVLS."""

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from joint_start import solve
from knee_native import probe
from knee_witness import Captured
from native_report import save
from shoulder_budget import separator


def pairs(M, target):
    # A two-dimensional zonotope has edge normals perpendicular to its generators.
    for i, j in combinations(range(len(target)), 2):
        X = M[[i, j]]
        v = X[:, np.any(X != 0, axis=0)]
        normal = np.stack([-v[1], v[0]], axis=1)
        if len(normal):
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        directions = np.vstack((np.eye(2), normal))
        # Also test parallel directions for rank-one generators.
        if len(normal):
            directions = np.vstack((directions, normal[0, ::-1] * [1, -1]))
        directions = np.vstack([directions, -directions])
        gap = directions @ target[[i, j]] - np.maximum(directions @ v, 0).sum(axis=1)
        k = gap.argmax()
        yield i, j, gap[k], directions[k]


def screen(A, lo, hi, target, names, axes, lengths):
    M = A * (hi - lo)
    rhs = target - A @ lo
    failures = []
    count = 0
    for i, j, gap, u in pairs(M, rhs):
        count += 1
        ids = [i, j]
        if gap <= 1e-6:
            continue
        r, d = solve(A[ids], lo, hi, target[ids])[2:4]
        if d < gap - 1e-7 or abs(d - np.linalg.norm(r)) > 1e-6:
            raise ValueError("dual")
        w, _leak, raw = separator(M[ids], rhs[ids])
        failures.append(
            {
                "axis1": axes[i],
                "axis2": axes[j],
                "w1": u[0],
                "w2": u[1],
                "gap": gap,
                "distance": d,
                "work": w @ rhs[ids],
                "leak": raw,
                "base_projection": u @ (A[ids] @ lo),
                "target_projection": u @ target[ids],
                "active_max": np.maximum(u @ M[ids], 0).sum(),
            }
        )
    if count != 3486:
        raise ValueError("layout")
    raise Captured(failures)


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    try:
        probe(
            Path(folder),
            lib,
            1,
            int(deg),
            True,
            True,
            equilibrium="static",
            audit=screen,
        )
    except Captured as record:
        save(Path(out), "pairs_" + deg, record.args[0])
