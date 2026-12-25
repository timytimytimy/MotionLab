"""Virtual work of an unattached nearest-surface normal. Diagnostic only."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_start import solve
from knee_native import probe
from knee_witness import Captured
from loaded_start import align
from native_report import save
from rib_blade import mesh
from surface_distance import nearest


class Direction:
    include_levator = True
    load_start = staticmethod(align)

    def support(self, d, P, *args):
        m = d.model
        _, X = mesh(m, d, "torso_geom_13")
        self.rows = []
        self.columns = []
        for side in "rl":
            name = "scapula_" + side
            _, Y = mesh(m, d, name)
            distance, x, y = nearest(X, Y)
            if distance <= 0:
                raise ValueError("intersection")
            normal = (y - x) / distance

            def jac(p, body):
                J = np.zeros((3, m.nv))
                mj.mj_jac(m, d, J, None, p, m.body(body).id)
                return J @ P

            v = normal @ (jac(y, name) - jac(x, "torso"))
            np.testing.assert_allclose(v[:6], 0, atol=1e-10)
            self.columns.append(v[6:])
            self.rows.append({"side": side, "gap_mm": 1000 * distance})

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        from scipy.optimize import linprog, lsq_linear

        for row, v in zip(self.rows, self.columns, strict=True):
            side = row["side"]
            ix = [
                i
                for i, n in enumerate(axes)
                if "clavicular" in n and n.endswith("_" + side)
            ]
            if len(ix) != 5:
                raise ValueError("axes")
            U = A[ix]
            rhs = target[ix] - U @ lo
            mat = U * (hi - lo)
            r, bound = solve(U, lo, hi, target[ix])[2:4]
            projection = -r @ v[ix] / np.linalg.norm(r)
            sol = lsq_linear(
                np.column_stack([mat, v[ix]]),
                rhs,
                bounds=(np.zeros(439), np.r_[np.ones(438), np.inf]),
                method="bvls",
                max_iter=1500,
            )
            if not sol.success or np.linalg.norm(sol.fun) > bound + 1e-6:
                raise ValueError("fit")
            ranges = []
            for sign in [1, -1]:
                result = linprog(
                    np.r_[np.zeros(438), sign],
                    A_eq=np.column_stack([mat, v[ix]]),
                    b_eq=rhs,
                    bounds=[(0, 1)] * 438 + [(0, None)],
                    method="highs",
                )
                if not result.success or max(abs(result.eqlin.residual)) > 1e-6:
                    raise ValueError(result.message)
                ranges.append(result.x[-1])
            row.update(
                min_N=ranges[0],
                max_N=ranges[1],
                original=bound,
                normal_projection_mm=projection * 1000,
                relaxed=np.linalg.norm(sol.fun),
                hypothetical_N=sol.x[-1],
                applied_N=0,
            )
        coupled = []
        for scope, prefix in [
            ("bilateral", ("sternoclavicular", "acromioclavicular")),
            (
                "upper",
                (
                    "sternoclavicular",
                    "acromioclavicular",
                    "elv_angle",
                    "shoulder_elv",
                    "shoulder_rot",
                    "elbow_flex",
                    "pro_sup",
                ),
            ),
            ("whole", ("",)),
        ]:
            ids = [i for i, n in enumerate(axes) if n.startswith(prefix)]
            U = A[ids]
            rhs = target[ids] - U @ lo
            mat = np.column_stack([U * (hi - lo), np.stack(self.columns, axis=1)[ids]])
            sol = lsq_linear(
                mat,
                rhs,
                bounds=(np.zeros(440), np.r_[np.ones(438), np.inf, np.inf]),
                method="bvls",
                max_iter=1500,
            )
            if not sol.success:
                raise ValueError("fit")
            direction = sol.fun / max(1e-10, np.linalg.norm(sol.fun))
            cost = direction @ mat
            if np.linalg.norm(sol.fun) > 1e-6 and min(cost[-2:]) < -1e-7:
                raise ValueError("dual")
            dual = np.minimum(cost[:-2], 0).sum() - direction @ rhs
            if (
                np.linalg.norm(sol.fun) > 1e-6
                and abs(dual - np.linalg.norm(sol.fun)) > 1e-6
            ):
                raise ValueError("bound")
            coupled.append(
                {
                    "scope": scope,
                    "axes": len(ids),
                    "original": solve(U, lo, hi, target[ids])[3],
                    "relaxed": np.linalg.norm(sol.fun),
                    "peak_axis": axes[ids[np.argmax(abs(sol.fun))]]
                    if np.linalg.norm(sol.fun) > 1e-6
                    else "",
                    "right_N": sol.x[-2],
                    "left_N": sol.x[-1],
                }
            )
        raise Captured(self.rows, coupled)


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    try:
        probe(
            Path(folder),
            lib,
            1,
            int(deg),
            True,
            True,
            equilibrium="static",
            audit=Direction(),
        )
    except Captured as record:
        save(Path(out), "direction_" + deg, record.args[0])
        save(Path(out), "joint_" + deg, record.args[1])
