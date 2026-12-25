"""Which anatomical subproblem precludes static upper-arm balance?"""

import sys
from pathlib import Path

import numpy as np
from blade_work import audit, save, solve
from shoulder_budget import peak_factor, separator


def split(label, axes, names, A, limits, target):
    lo, hi = limits
    for name, ids in [
        ("girdle", slice(0, 5)),
        ("humerus", slice(5, 8)),
        ("arm", slice(5, 10)),
        ("all", slice(0, 10)),
    ]:
        a = A[ids]
        t = target[ids]
        e, d = solve(a, lo, hi, t)[2:4]
        if abs(np.linalg.norm(e) - d) > 1e-6:
            raise ValueError("dual")
        M = a * (hi - lo)
        rhs = t - a @ lo
        w, _, raw = separator(M, rhs)
        factor = peak_factor(a, rhs, hi - lo)
        u = -e / np.linalg.norm(e) if d > 1e-6 else np.zeros(len(e))
        floor = (u @ a) * lo
        inc = np.maximum(u @ M, 0)
        if abs(u @ t - floor.sum() - inc.sum() - d) > 1e-6:
            raise ValueError("budget")
        yield {
            "pose": label,
            "group": name,
            "residual": d,
            "ignore_floor": solve(a, np.zeros_like(lo), hi, t)[3],
            "factor": factor if factor is not None else "infeasible",
            "work": w @ rhs,
            "leak": raw,
            "demand": u @ t,
            "floor": floor.sum(),
            "capacity": inc.sum(),
            "opposing": names[floor.argmin()] if floor.min() < -1e-8 else "",
            "opposing_Nm": min(0, floor.min()),
            "provider": names[inc.argmax()] if inc.max() > 1e-8 else "",
            "provider_Nm": inc.max(),
        }


if __name__ == "__main__":
    folder, lib, source, data, out, deg = sys.argv[1:]
    save(
        Path(out),
        "split_" + deg,
        list(
            audit(Path(folder), lib, Path(source), Path(data), int(deg), inspect=split)
        ),
    )
