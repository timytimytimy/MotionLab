"""Lexicographic torque objectives with no ad hoc torque scale."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from native_report import save
from scipy.optimize import linprog
from trc_combined import dynamic
from trc_fixture import build, starts, surface


def allocate(M, y, baseline, mode):
    if len(y) != 64 or mode not in ("distal", "proximal", "sum"):
        raise ValueError("protocol")
    n = M.shape[1]
    # epigraph per axis, plus a shared cap. Always preserve physical muscle bounds.
    mat = np.vstack(
        [np.c_[M, -np.eye(64), np.zeros(64)], np.c_[-M, -np.eye(64), np.zeros(64)]]
    )
    b = np.r_[y, -y]
    lim = np.full(64, np.inf)
    stages = []
    if mode == "distal":
        stages.append(np.r_[10:12, 22:64])
    if mode == "proximal":
        stages.append(np.arange(64))
    for ids in stages:
        block = np.c_[np.zeros((len(ids), n)), np.eye(64)[ids], -np.ones(len(ids))]
        fit = linprog(
            np.r_[np.zeros(n + 64), 1.0],
            A_ub=np.vstack([mat, block]),
            b_ub=np.r_[b, np.zeros(len(ids))],
            bounds=[(0, 1)] * n + [(0, None)] * 65,
            method="highs",
        )
        if not fit.success:
            raise ValueError(fit.message)
        lim[ids] = fit.fun
    fit = linprog(
        np.r_[np.zeros(n), np.ones(64), 0.0],
        A_ub=mat,
        b_ub=b,
        bounds=[(0, 1)] * n + [(0, k) for k in lim] + [(0, 0)],
        method="highs",
    )
    if not fit.success:
        raise ValueError(fit.message)
    x = fit.x[:n].clip(0, 1)
    err = abs(M @ x - y)
    if max(err - lim) > 1e-6 or abs(sum(err) - fit.fun) > 1e-6:
        raise ValueError("lexicographic residual")
    return x, max(err), None


def evaluate(r, root, cases, dest, mass, mode, windows):
    r.recruitment = mode
    with TemporaryDirectory() as tmp:
        data = []
        for row in dynamic(r, Path(tmp), root, cases, windows, None, True):
            data.append(row)
            save(dest, mode + "_" + str(mass), data)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:8])
    kg = int(sys.argv[8])
    mode = sys.argv[9]
    r = build(folder, lib, source, kg)
    cases = starts(r, root, poses, cache)
    surface(r)
    if "--flight" in sys.argv:
        r.m.geom_conaffinity[r.m.geom("bar_load").id] = 0
    evaluate(r, root, cases, dest, kg, mode, 10)
