"""One-axis intervals and irreducible coupled infeasibility in each unloaded start."""

import sys
from pathlib import Path

import numpy as np
from joint_start import solve
from knee_native import probe
from native_report import save
from shoulder_budget import peak_factor, separator


class Captured(Exception):
    pass


def analyze(A, lo, hi, target, names, axes, lengths):
    if (hi < lo).any() or A.shape != (len(axes), 436):
        raise ValueError("bank")
    M = A * (hi - lo)
    rhs = target - A @ lo
    ranges = []
    for i, n in enumerate(axes):
        lower = np.minimum(M[i], 0).sum()
        upper = np.maximum(M[i], 0).sum()
        ranges.append(
            {
                "axis": n,
                "required": rhs[i],
                "min": lower,
                "max": upper,
                "gap": max(0.0, lower - rhs[i], rhs[i] - upper),
            }
        )

    def bounds(ix):
        return solve(A[ix], lo, hi, target[ix])[2:4]

    groups = {
        "all": list(range(len(axes))),
        "shoulder": [i for i, n in enumerate(axes) if "clavicular" in n],
    }
    groups["remaining"] = [i for i in groups["all"] if i not in groups["shoulder"]]
    result = []
    paths = []
    for name, ids in groups.items():
        err, dual = bounds(ids)
        if abs(np.linalg.norm(err) - dual) > 1e-6:
            raise ValueError("dual mismatch")
        if dual < 1e-6:
            continue
        ix = ids.copy()
        for i in np.array(ids)[np.argsort(abs(err), kind="stable")]:
            sub = [j for j in ix if j != i]
            if sub and bounds(sub)[1] > 1e-6:
                ix = sub
        r, d = bounds(ix)
        w, leak, raw = separator(M[ix], rhs[ix])
        peak = peak_factor(A[ix], rhs[ix], hi - lo)
        if peak is None and (w @ rhs[ix] < 1e-6 or raw > 1e-8):
            raise ValueError("inconclusive cone")
        if peak is not None and peak <= 1:
            raise ValueError("capacity contradiction")
        for k, i in enumerate(ix):
            for j in np.flatnonzero(np.max(abs(A[ix]), axis=0) > 1e-12):
                paths.append(
                    {
                        "set": name,
                        "axis": axes[i],
                        "muscle": names[j],
                        "arm": A[i, j],
                        "base_N": lo[j],
                        "span_N": hi[j] - lo[j],
                        "projection": w @ M[ix, j],
                    }
                )
            sub = [j for j in ix if j != i]
            left = np.linalg.norm(bounds(sub)[0]) if sub else 0
            if left > 1e-6:
                raise ValueError("not minimal")
            result.append(
                {
                    "set": name,
                    "full_norm": np.linalg.norm(err),
                    "subset_bound": d,
                    "factor": "infeasible" if peak is None else peak,
                    "axis": axes[i],
                    "residual": r[k],
                    "alone_gap": ranges[i]["gap"],
                    "without_norm": left,
                    "weight": w[k],
                    "work": w @ rhs[ix],
                    "unit_leak": leak,
                    "raw_leak": raw,
                }
            )
    return ranges, result, paths


def run(folder, lib, deg):
    def audit(*args):
        raise Captured(analyze(*args))

    try:
        probe(folder, lib, 1, deg, True, True, equilibrium="static", audit=audit)
    except Captured as record:
        return record.args[0]
    raise ValueError("missing target")


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    ranges, rows, paths = run(Path(folder), lib, int(deg))
    save(Path(out), "range_" + deg, ranges)
    save(Path(out), "witness_" + deg, rows)
    save(Path(out), "paths_" + deg, paths)
