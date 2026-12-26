"""Nonlinear replay and minimum peak activation-fraction allocation on every free axis."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from scipy.optimize import linprog
from trc_realize import attach, invert
from trc_rig import FRAMES, Rig, collect


def allocate(G, M, rhs):
    k, n = G.shape[1], M.shape[1]
    result = linprog(
        np.r_[np.zeros(k + n), 1.0],
        A_eq=np.column_stack([G, M, np.zeros(len(rhs))]),
        b_eq=rhs,
        A_ub=np.column_stack([np.zeros((n, k)), np.eye(n), -np.ones(n)]),
        b_ub=np.zeros(n),
        bounds=[(0, None)] * k + [(0, 1)] * (n + 1),
        method="highs",
    )
    if not result.success:
        raise ValueError(("no equilibrium", result.message))
    v, x = result.x[:k], result.x[k:-1]
    if min(v) < -1e-8 or min(x) < -1e-8 or max(x) > 1 + 1e-8:
        raise ValueError("bounds")
    np.testing.assert_allclose(G @ v + M @ x, rhs, atol=1e-6, rtol=0)
    return v, np.clip(x, 0, 1)


def run(r, root, donors, out):
    for i, f in enumerate(FRAMES, 1):
        orig = r.read(f)
        name = f"dev01_{i}.npz"
        with np.load(root / name) as pack:
            if pack["allow_training"] or pack["frames"].tolist() != [f]:
                raise ValueError("scope")
            q = pack["qpos"][0]
        p, err = r.full(q)
        if err > 1e-8:
            raise ValueError("reset")
        v, x = allocate(r.G, r.M, r.target)
        wanted = r.low + (r.high - r.low) * x
        act, actual = invert(
            lambda u, f=f: r.force(u, donors[f]), r.start, r.end, wanted, r.low, r.high
        )
        residue = r.C @ actual + r.G @ v - r.rhs
        if max(abs(residue)) > 1e-6 or len(act) != 428:
            raise ValueError("realization")
        out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            out / name,
            qpos=p[None],
            frames=[f],
            act=act,
            forces=actual,
            allow_training=False,
        )
        row = {
            "frame": f,
            "channels": len(act),
            "peak_fraction": max(x),
            "max_activation": max(act),
            "max_force_difference_N": max(abs(actual - wanted)),
            "max_root_error": max(abs(residue[:6])),
            "max_joint_error_Nm": max(abs(residue[6:])),
            "thumb_min_N": min(actual[420:]),
            "thumb_max_N": max(actual[420:]),
            "root_angle_change_deg": np.degrees(
                2 * np.arccos(min(1, abs(p[3:7] @ orig[3:7])))
            ),
        }
        print(row, flush=True)
        yield row


if __name__ == "__main__":
    folder, lib, source, root, out, dest = map(Path, sys.argv[1:])
    rig = Rig(folder, lib, source, thumb=True)
    donors = {}
    collect(folder, source, lambda *args: attach(donors, *args))
    save(dest, "static", list(run(rig, root, donors, out)))
