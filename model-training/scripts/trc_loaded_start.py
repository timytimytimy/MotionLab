"""Static hand-bar-back recruitment followed by forward dynamics without prescribed reactions."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linprog
from trc_combined import dynamic
from trc_fixture import build, starts, surface
from trc_seat import limits, seat
from trc_static_bar import axes, balance, columns, save, sites


def plan(M, y, J, load):
    k, n = M.shape
    m = J.shape[1]
    ref = balance(M, y, J, load)
    if ref is None:
        raise ValueError("load infeasible")
    peak = ref[0]
    A = np.c_[M, J[:k]]
    eq = np.c_[np.zeros((6, n)), J[k:]]
    H = np.vstack([np.c_[A, -np.eye(k)], np.c_[-A, -np.eye(k)]])
    fit = linprog(
        np.r_[np.zeros(n + m), np.ones(k)],
        A_ub=H,
        b_ub=np.r_[y, -y],
        A_eq=np.c_[eq, np.zeros((6, k))],
        b_eq=load,
        bounds=[(0.0, 1.0)] * n + [(0, None)] * m + [(0, peak)] * k,
        method="highs",
    )
    if not fit.success:
        raise ValueError(fit.message)
    x = fit.x[:n].clip(0, 1)
    f = fit.x[n : n + m]
    err = abs(M @ x + J[:k] @ f - y)
    if (
        max(
            abs(max(err) - peak),
            abs(sum(err) - fit.fun),
            max(abs(J[k:] @ f - load)),
            -min(f),
        )
        > 1e-6
    ):
        raise ValueError("static solution")
    return x, f, peak


def trials(r, root, cases, dest, mass, offset=None):
    box = limits(r.folder)
    _, idx = axes(r)
    results = []
    for row, q in cases:
        q1, info = seat(r, row, q, box, offset)
        if info["other_mesh_collisions"] or info["outward_hits"]:
            raise ValueError("intersect")
        r.endpoint()
        if offset is None:
            contacts = list(sites(r))
        else:
            from trc_points import pads
            from trc_static_bar import back_sites

            contacts = list(pads(r)) + list(back_sites(r))
        if len(contacts) != 12 or max(abs(c[-1]) for c in contacts) > 1e-6:
            raise ValueError("tangency")
        J = columns(r, idx, contacts, False)
        ids = np.flatnonzero(np.any(r.M[idx] != 0, axis=0))
        M = r.M[idx][:, ids]
        y = r.target[idx]
        load = np.r_[-mass * r.m.opt.gravity, np.zeros(3)]
        if getattr(r, "minimum_effort", False):
            from trc_effort import effort

            x, f, peak = effort(M, y, J, load)
        else:
            x, f, peak = plan(M, y, J, load)
        Z = J[len(idx) + 2] * f
        parts = {
            key: sum(
                Z[16 * i : 16 * i + 16].sum()
                for i, c in enumerate(contacts)
                if c[0] == key
            )
            for key in ("l", "r", "back")
        }
        r.recruitment = "loaded"
        r.static_solution = ids, x, J[: len(idx)] @ f, peak
        margins = r.m.geom_margin.copy()
        traces = []
        gaps = r.m.geom_gap.copy()
        try:
            surface(r)
            with TemporaryDirectory() as tmp:
                (trial,) = dynamic(r, Path(tmp), root, [(row, q1)], 10, traces, True)
        finally:
            r.m.geom_margin[:] = margins
            r.m.geom_gap[:] = gaps
        trial.update({k + "_plan_N": v for k, v in parts.items()})
        if offset is not None:
            trial.update({k: v for k, v in info.items() if k not in trial})
            trial.update(
                {k + "_actual_N": np.mean([z[k] for z in traces]) for k in parts}
            )
            trial["peak_fraction"] = max(x)
            trial["peak_static_error_Nm"] = peak
            trial["end_together"] = traces[-1]["together"]
        results.append(trial)
        save(
            dest,
            (
                "loaded_"
                if offset is None
                else "effort_"
                if getattr(r, "minimum_effort", False)
                else "margin_"
                if getattr(r, "preserve_margin", False)
                else "refit_"
            )
            + str(mass),
            results,
        )


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:8])
    kg = int(sys.argv[8])
    rig = build(folder, lib, source, kg)
    rig.minimum_effort = "--effort" in sys.argv
    if rig.minimum_effort and not {"--refit", "--margin"}.issubset(sys.argv):
        raise ValueError("require interior trial")
    rig.preserve_margin = "--margin" in sys.argv
    cases = starts(rig, root, poses, cache)
    if "--refit" in sys.argv:
        from trc_bar_capacity import PARAMS
        from trc_combined_report import read

        shifts = read(dest, "direction")
        if [z["axis"] for z in shifts] != PARAMS:
            raise ValueError("axis order")
        ray = read(dest, "ray")
        if [int(z["offset"]) for z in ray] != [2, 4, 8, 16, 32]:
            raise ValueError("offsets")
        deg = next(
            float(z["offset"])
            for z in ray
            if float(z["inner_kg"]) >= 20
            and z["inward_hits"] == "2"
            and z["outward_hits"] == "0"
        )
        direction = np.array([float(z["direction"]) for z in shifts])
        if abs(np.linalg.norm(direction) - 1) > 1e-8:
            raise ValueError("direction")
        trials(
            rig,
            root,
            [z for z in cases if z[0]["chart"] == 60],
            dest,
            kg,
            np.deg2rad(deg) * direction,
        )
    else:
        trials(rig, root, cases, dest, kg)
