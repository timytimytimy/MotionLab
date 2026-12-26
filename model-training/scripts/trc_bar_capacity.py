"""Constrained search on one development start, leaving four repeats for replay."""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from trc_fixture import FRAMES, build, starts
from trc_seat import AC, JOINTS, SC, limits, seat
from trc_static_bar import axes, balance, columns, save

PARAMS = [*SC, *AC, *JOINTS]


def capacity(M, y, J, weight):
    n = M.shape[1]
    m = J.shape[1]
    A = np.vstack(
        [
            np.c_[M, J[: len(y)], np.zeros(len(y))],
            np.c_[np.zeros((6, n)), J[len(y) :], -weight],
        ]
    )
    rhs = np.r_[y, np.zeros(6)]
    fit = linprog(
        np.r_[np.zeros(n + m), -1.0],
        A_eq=A,
        b_eq=rhs,
        bounds=[(0, 1)] * n + [(0, None)] * (m + 1),
        method="highs",
    )
    if fit.status == 2:
        return None
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.eqlin.marginals
    dual = w @ rhs + sum(fit.upper.marginals[:n])
    if (
        max(
            max(abs(A @ fit.x - rhs)),
            abs(dual - fit.fun),
            -min(fit.x),
            max(fit.x[:n]) - 1,
        )
        > 1e-6
    ):
        raise ValueError("capacity")
    return -fit.fun


def evaluate(r, case, q, bounds, offset):
    _, idx = axes(r)
    q1, info = seat(r, case, q, bounds, offset)
    if info["other_mesh_collisions"] or info["outward_hits"]:
        raise ValueError("collision")
    r.endpoint()
    from trc_static_bar import back_sites

    contacts = r.fixed_sites + list(back_sites(r))
    if len(contacts) != 12 or max(abs(c[-1]) for c in contacts) > 1e-6:
        raise ValueError("tangency")
    M = r.M[idx]
    M = M[:, np.any(M != 0, axis=0)]
    y = r.target[idx]
    weight = np.r_[-r.m.opt.gravity, np.zeros(3)]
    for name, outer in (("inner", False), ("outer", True)):
        J = columns(r, idx, contacts, outer)
        info[name + "_kg"] = capacity(M, y, J, weight)
        gap = balance(M, y, J, 20 * weight)
        if gap is None:
            raise ValueError("shaft")
        info[name + "_20_Nm"] = gap[0]
    return q1, info


def run(r, cases, dest):
    bounds = limits(r.folder)
    case, q = next(
        (a, x) for a, x in cases if a["frame"] == FRAMES[0] and a["chart"] == 60
    )
    data = []
    for i, axis in enumerate(PARAMS):
        for deg in [0, -1, 1] if i == 0 else [-1, 1]:
            offset = np.eye(12)[i] * np.deg2rad(deg)
            _, row = evaluate(r, case, q, bounds, offset)
            row.update(axis=axis, shift=deg)
            data.append(row)
            save(dest, "scan", data)
            print(row, flush=True)
    grad = np.array(
        [
            (data[2 * i + 2]["inner_kg"] - data[2 * i + 1]["inner_kg"]) / 2
            for i in range(12)
        ]
    )
    direction = grad / np.linalg.norm(grad)
    save(
        dest,
        "direction",
        [
            {"axis": n, "gradient": g, "direction": d}
            for n, g, d in zip(PARAMS, grad, direction, strict=True)
        ],
    )
    search = []
    for deg in [2, 4, 8, 16, 32]:
        _, row = evaluate(r, case, q, bounds, np.deg2rad(deg) * direction)
        row["offset"] = deg
        search.append(row)
        save(dest, "ray", search)
        print(row, flush=True)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:])
    rig = build(folder, lib, source, 20)
    run(rig, starts(rig, root, poses, cache), dest)
