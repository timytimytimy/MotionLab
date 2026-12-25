"""Bracket the static load set with inscribed and circumscribed friction polygons."""

import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from bar_balance import run, save


def bracket(A, lo, hi, t, C, W, g, normals, mu, n, inner):
    M = A * (hi - lo)
    M = M[:, np.linalg.norm(M, axis=0) > 1e-12]
    m = M.shape[1]
    eye = np.eye(m + 19)
    force = eye[m:-1]
    E = np.vstack(
        [M @ eye[:m] + C @ force, W @ force - np.outer(np.r_[g, np.zeros(3)], eye[-1])]
    )
    b = np.r_[t - A @ lo, np.zeros(6)]
    cone = []
    for j, N in zip([6, 15], normals, strict=True):
        if abs(np.linalg.norm(N) - 1) > 1e-10:
            raise ValueError("normal")
        T = np.linalg.svd(N[None, :])[2][1:]
        angle = 2 * np.pi * np.arange(n) / n
        tang = np.stack([np.cos(angle), np.sin(angle)], 1) @ T
        slope = mu * (np.cos(np.pi / n) if inner else 1.0)
        cone.append(np.vstack([-N, tang - slope * N]) @ force[j : j + 3])
    D = np.vstack(cone)
    ends = []
    for sign in (1, -1):
        res = linprog(
            sign * eye[-1],
            A_ub=D,
            b_ub=np.zeros(len(D)),
            A_eq=E,
            b_eq=b,
            bounds=[(0, 1)] * m + [(None, None)] * 18 + [(0, None)],
            method="highs",
        )
        if res.status == 2:
            if ends:
                raise ValueError("inconsistent feasibility")
            return None
        if not res.success:
            raise ValueError(res.message)
        err = max(
            max(abs(E @ res.x - b)),
            max(D @ res.x),
            max(-res.x[:m], default=0),
            max(res.x[:m] - 1, default=0),
        )
        dual = res.eqlin.marginals @ b + res.upper.marginals[:m].sum()
        if err > 1e-6 or abs(dual - res.fun) > 1e-6:
            raise ValueError("certificate")
        ends.append(res.x[-1])
    return ends


def inspect(deg, level, A, lo, hi, t, C, W, g, normals):
    for mu in (0.5, 1.0):
        for n in (16, 64, 256):
            inner, outer = [
                bracket(A, lo, hi, t, C, W, g, normals, mu, n, i) for i in (True, False)
            ]
            if inner and (
                not outer or inner[1] > outer[1] + 1e-6 or inner[0] < outer[0] - 1e-6
            ):
                raise ValueError("inclusion")
            yield dict(
                deg=deg,
                level=level,
                mu=mu,
                n=n,
                outer_empty=int(outer is None),
                min_outer=outer[0] if outer else None,
                min_inner=inner[0] if inner else None,
                max_inner=inner[1] if inner else None,
                max_outer=outer[1] if outer else None,
            )


if __name__ == "__main__":
    folder, lib, source, out = sys.argv[1:]
    save(
        Path(out),
        "capacity",
        list(run(Path(folder), lib, Path(source), inspect=inspect)),
    )
