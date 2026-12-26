"""Audit signed static margins and coupled certificates in the actual bilateral pose."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from scipy.optimize import linprog
from trc_fixture import FRAMES, build, starts, surface
from trc_recruit import AC, JOINTS, SC, groups, solve


def axes(r):
    names = [j + "_" + s for s in "rl" for j in [*SC, *AC, *JOINTS]]
    names.extend(r.names[i - 6] for row, _, _ in groups(r) for i in row)
    if len(set(names)) != 64:
        raise ValueError("coverage")
    return names, np.array([r.names.index(n) + 6 for n in names])


def certificate(M, rhs):
    n = M.shape[1]
    result = linprog(
        np.r_[np.zeros(n), 1],
        A_ub=np.c_[np.vstack([M, -M]), -np.ones(2 * len(rhs))],
        b_ub=np.r_[rhs, -rhs],
        bounds=[(0, 1)] * n + [(0, None)],
        method="highs",
    )
    if not result.success:
        raise ValueError(result.message)
    w = np.subtract(*np.split(result.ineqlin.marginals, 2))
    bound = w @ rhs - np.maximum(w @ M, 0).sum()
    if (
        not np.isfinite(bound)
        or sum(abs(w)) > 1 + 1e-7
        or abs(bound - max(abs(M @ result.x[:-1] - rhs))) > 1e-6
    ):
        raise ValueError("dual mismatch")
    return bound, w


def audit(r, root, cases, dest):
    names, idx = axes(r)
    girdle = np.r_[0:5, 12:17]
    distal = np.r_[10:12, 22:64]
    subsets = {
        "girdle": girdle,
        "arm": np.r_[0:24],
        "digits": np.r_[24:64],
        "wrist_digits": distal,
        "all": np.arange(64),
    }
    rows = []
    overview = []
    weights = []
    for case, q in cases:
        f = case["frame"]
        r.read(f)
        r.equipment.target_pose = q[-7:]
        r.forward(q[:-7])
        r.endpoint()
        with np.load(root / f"dev01_{FRAMES.index(f) + 1}.npz") as pack:
            if pack["allow_training"] or pack["frames"].tolist() != [f]:
                raise ValueError("input")
            act = pack["act"]
        # The lumbar donor has no arm leverage. Its force is never optimized here.
        if np.any(r.C[idx, 380:420]):
            raise ValueError("lumbar torque")
        force = r.force(act, lambda _: r.low[380:420])
        ids = np.flatnonzero(np.any(r.M[idx] != 0, axis=0))
        M = r.M[idx][:, ids]
        y = r.target[idx]
        start = (force[ids] - r.low[ids]) / (r.high[ids] - r.low[ids])
        x, peak, _ = solve(M, y, start.clip(0, 1))
        key = {"frame": f, "chart": case["chart"]}
        residual = M @ x - y
        for label, I in subsets.items():
            val, w = certificate(M[I], y[I])
            if label == "all" and abs(peak - val) > 1e-6:
                raise ValueError("baseline")
            overview.append(
                {
                    **key,
                    "group": label,
                    "axes": len(I),
                    "minimum_Nm": val,
                    "baseline_Nm": max(abs(residual[I])),
                }
            )
            for j, c in zip(I, w, strict=True):
                if abs(c) > 1e-10:
                    weights.append(
                        {
                            **key,
                            "group": label,
                            "axis": names[j],
                            "weight": c,
                            "required_Nm": y[j],
                        }
                    )
        for i, n in enumerate(names):
            lo = np.minimum(0, M[i]).sum()
            hi = np.maximum(0, M[i]).sum()
            rows.append(
                {
                    **key,
                    "axis": n,
                    "n_plus": int(sum(M[i] > 1e-10)),
                    "n_minus": int(sum(M[i] < -1e-10)),
                    "lower_Nm": lo,
                    "upper_Nm": hi,
                    "required_Nm": y[i],
                    "margin_Nm": min(y[i] - lo, hi - y[i]),
                    "baseline_error_Nm": residual[i],
                }
            )
        print(key, overview[-5:], flush=True)
    save(dest, "axis", rows)
    save(dest, "capacity", overview)
    save(dest, "witness", weights)


if __name__ == "__main__":
    folder, lib, source, root, poses, cache, dest = map(Path, sys.argv[1:])
    rig = build(folder, lib, source, 20)
    cases = starts(rig, root, poses, cache)
    surface(rig)
    audit(rig, root, cases, dest)
