"""Simultaneous foot, hand and scapular contacts on the same free body."""

import sys
from pathlib import Path

import numpy as np
from knee_support import Audit
from scipy.optimize import linprog
from trc_bar_capacity import PARAMS
from trc_combined_report import read
from trc_fixture import build, starts
from trc_points import pads
from trc_seat import limits, seat
from trc_static_bar import back_sites, columns, save


def direction(source):
    data = read(source, "direction")
    if [z["axis"] for z in data] != PARAMS:
        raise ValueError("axis order")
    v = np.array([float(z["direction"]) for z in data])
    ray = read(source, "ray")
    deg = next(
        float(z["offset"])
        for z in ray
        if float(z["inner_kg"]) >= 20
        and z["inward_hits"] == "2"
        and z["outward_hits"] == "0"
    )
    return np.deg2rad(deg) * v


def whole(M, y, J, G, load):
    k, n = M.shape
    m = J.shape[1]
    t = G.shape[1]
    A = np.c_[M, J[:k], G]
    E = np.c_[np.zeros((6, n)), J[k:], np.zeros((6, t))]
    eq = np.vstack([A[:6], E])
    b = np.r_[y[:6], load]
    result = linprog(
        np.r_[np.zeros(n + m + t), 1.0],
        A_eq=np.c_[eq, np.zeros(12)],
        b_eq=b,
        A_ub=np.c_[np.vstack([A[6:], -A[6:]]), -np.ones(2 * (k - 6))],
        b_ub=np.r_[y[6:], -y[6:]],
        bounds=[(0, 1)] * n + [(0, None)] * (m + t + 1),
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    w = np.subtract(*np.split(result.ineqlin.marginals, 2))
    v = result.eqlin.marginals
    dual = w @ y[6:] + v @ b - np.maximum(w @ M[6:] + v[:6] @ M[:6], 0).sum()
    z = result.x[:-1]
    check = max(
        abs(result.fun - dual),
        abs(max(abs(A[6:] @ z - y[6:])) - result.fun),
        max(abs(eq @ z - b)),
        max(w @ A[6:, n:] + v @ eq[:, n:]),
        sum(abs(w)) - 1,
        -min(z),
        max(z[:n]) - 1,
    )
    if not np.isfinite(check) or check > 1e-6:
        raise ValueError("residual")
    return result.fun, w, check


def run(r, root, cases, dest):
    box = limits(r.folder)
    rows = []
    offset = direction(dest)
    for row, q in cases:
        if row["chart"] != 60:
            continue
        for tag, shift in [("seated", np.zeros(12)), ("margin", offset)]:
            r.preserve_margin = tag == "margin"
            _, info = seat(r, row, q, box, shift)
            if info["other_mesh_collisions"] or info["outward_hits"]:
                raise ValueError("geometry")
            r.endpoint()
            foot = Audit()
            foot.support(r.d, r.P, None, None, None, None)
            contacts = list(pads(r)) + list(back_sites(r))
            if len(contacts) != 12 or max(abs(c[-1]) for c in contacts) > 1e-6:
                raise ValueError("contact")
            for outer, G in [(False, foot.inside), (True, foot.Q)]:
                J = columns(r, np.arange(len(r.target)), contacts, outer)
                for kg in [5, 20]:
                    val, w, check = whole(
                        r.M, r.target, J, G, np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
                    )
                    rec = {
                        "frame": row["frame"],
                        "pose": tag,
                        "outer": outer,
                        "kg": kg,
                        "peak_Nm": val,
                        "max_error": check,
                        "axes": " ".join(
                            r.names[i] for i in np.flatnonzero(abs(w) > 1e-7)
                        ),
                    }
                    print(rec, flush=True)
                    rows.append(rec)
            save(dest, "whole", rows)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:])
    rig = build(folder, lib, source, 20)
    run(rig, root, starts(rig, root, poses, cache), dest)
