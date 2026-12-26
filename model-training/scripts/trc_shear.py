"""Static minimum ground shear versus the native zero-velocity inverse contact state."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from knee_support import Audit
from native_report import save
from scipy.optimize import linprog
from trc_capacity import capacity
from trc_rig import FRAMES, Rig


def shear(J, mu, M, target):
    # Square bounds contain each exact circular cone. Minimize sum of L-infinity tangential forces.
    n = len(mu)
    k = M.shape[1]
    normal = J[:, ::3]
    tangent = np.column_stack([J[:, 1::3], J[:, 2::3]])
    E = np.column_stack([normal, tangent, np.zeros_like(normal), M])
    B = np.eye(4 * n + k)
    N, X, Y, W = [B[i * n : (i + 1) * n] for i in range(4)]
    constraints = np.vstack([X - W, -X - W, Y - W, -Y - W, W - mu[:, None] * N])
    res = linprog(
        W.sum(axis=0),
        A_ub=constraints,
        b_ub=np.zeros(len(constraints)),
        A_eq=E,
        b_eq=target,
        bounds=[(0, None)] * n
        + [(None, None)] * (2 * n)
        + [(0, None)] * n
        + [(0, 1)] * k,
        method="highs",
    )
    if not res.success:
        raise ValueError(res.message)
    np.testing.assert_allclose(E @ res.x, target, atol=1e-6, rtol=0)
    if max(constraints @ res.x) > 1e-6:
        raise ValueError("cone")
    return res.fun


def run(r, root):
    for i, f in enumerate(FRAMES, 1):
        r.read(f)
        with np.load(root / f"dev01_{i}.npz") as raw:
            if raw["allow_training"] or raw["frames"].tolist() != [f]:
                raise ValueError("frame")
            q = raw["qpos"][0]
            forces = raw["forces"]
        r.forward(q)
        r.endpoint()
        m, d = r.m, r.d
        audit = Audit()
        audit.support(d, r.P, None, None, None, None)
        bound = shear(audit.frames, np.max(audit.mu, axis=1), r.M, r.target)
        no_shear, _ = capacity(audit.frames[:, ::3], r.M, r.target)
        d.qacc[:] = 0
        mj.mj_inverse(m, d)
        native = r.P.T @ d.qfrc_inverse
        tangent = []
        for j, c in enumerate(d.contact):
            if r.floor in c.geom and c.efc_address >= 0:
                v = np.empty(6)
                mj.mj_contactForce(m, d, j, v)
                tangent.append(np.linalg.norm(v[1:3]))
        if len(tangent) != len(audit.mu) or max(abs(native[:6])) > 1e-6:
            raise ValueError("base")
        gap = native - r.C @ forces
        yield {
            "frame": f,
            "points": len(tangent),
            "minimum_shear_lower_N": bound,
            "native_shear_N": sum(tangent),
            "any_normals_best_Nm": no_shear,
            "native_root_max": max(abs(native[:6])),
            "actual_gap_Nm": max(abs(gap[6:])),
            "one_axis": r.names[np.argmax(abs(gap[6:]))],
        }


if __name__ == "__main__":
    folder, lib, source, root, dest = map(Path, sys.argv[1:])
    save(dest, "shear", list(run(Rig(folder, lib, source, thumb=True), root)))
