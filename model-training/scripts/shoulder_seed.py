"""One-time coordinate change, no live shoulder constraint. Match linked anatomical poses."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC
from exact_joints import Exact
from joint_source import host
from joint_start import Joint
from native_contact import native
from native_report import save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


class Transfer:
    def __init__(self, folder, deg=None, chart="bounded"):
        self.linked = Exact(folder)
        self.deg = deg
        self.chart = chart
        self.coords = []
        self.rows = []

    def __call__(self, b, ex):
        src = self.linked
        m = ex.m
        ref = mj.MjData(src.m)
        d = mj.MjData(m)
        initial = b.initial.copy()
        if self.deg is not None:
            for side in "rl":
                initial["shoulder_elv_" + side] = np.radians(self.deg)
        src.forward(ref, initial)
        ex.forward(d, initial)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                initial[n] = ref.joint(n).qpos[0]
            if self.chart not in ("copy", "source"):
                acnames = [k + "_" + side for k in AC]
                blade = "scapula_" + side
                R0 = host(ref, blade)[1]

                def blade_error(angles):
                    initial.update(zip(acnames, angles))
                    ex.forward(d, initial)
                    return Rotation.from_matrix(R0.T @ host(d, blade)[1]).as_rotvec()

                bounds = (
                    np.array([m.joint(n).range for n in acnames]).T
                    if self.chart == "bounded"
                    else (-np.inf, np.inf)
                )
                res = least_squares(
                    blade_error,
                    [initial[n] for n in acnames],
                    bounds=bounds,
                    gtol=1e-12,
                    ftol=1e-12,
                    xtol=1e-12,
                )
                if not res.success:
                    raise RuntimeError("blade")
                blade_error(res.x)
            if self.chart == "source":
                continue
            names = [k + "_" + side for k in GH]
            arm = "humerus_" + side
            want = host(ref, arm)[1]

            def error(angles):
                initial.update(zip(names, angles))
                ex.forward(d, initial)
                return Rotation.from_matrix(want.T @ host(d, arm)[1]).as_rotvec()

            fit = least_squares(
                error,
                [initial[n] for n in names],
                bounds=np.array([m.joint(n).range for n in names]).T,
                gtol=1e-12,
                ftol=1e-12,
                xtol=1e-12,
            )
            if not fit.success:
                raise RuntimeError("shoulder chart")
            error(fit.x)
        ex.forward(d, initial)
        for side in "rl":
            for k in SC + AC + GH:
                n = k + "_" + side
                lo, hi = m.joint(n).range
                self.coords.append(
                    dict(
                        chart=self.chart,
                        deg=np.degrees(ref.joint("shoulder_elv_" + side).qpos[0]),
                        axis=n,
                        value=initial[n],
                        margin=min(initial[n] - lo, hi - initial[n]),
                    )
                )
            for body in ["clavicle", "scapula", "humerus", "ulna", "capitate"]:
                n = body + "_" + side
                x, R = host(ref, n)
                y, S = host(d, n)
                self.rows.append(
                    dict(
                        elevation=np.degrees(ref.joint("shoulder_elv_" + side).qpos[0]),
                        body=n,
                        error_mm=1000 * np.linalg.norm(x - y),
                        error_deg=np.degrees(Rotation.from_matrix(R.T @ S).magnitude()),
                        **{k: np.degrees(initial[k + "_" + side]) for k in GH},
                    )
                )
        return initial


def run(folder, lib, ms, mode, chart):
    if chart not in ("source", "bounded", "copy"):
        raise ValueError(chart)
    q = Joint(folder)
    q.balanced = mode == "reserve"
    q.economy = mode == "economy"
    transfer = Transfer(folder, chart=chart)
    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        500,
        q,
        joint_start=True,
        initial_pose=transfer,
        preserve_chart=chart == "source",
    )
    return result, q, transfer.rows


if __name__ == "__main__":
    dst = Path(sys.argv[3])
    mode = sys.argv[5]
    ms = float(sys.argv[4])
    result, q, rows = run(Path(sys.argv[1]), sys.argv[2], ms, mode, sys.argv[6])
    if ms == 1 and mode == "joint":
        save(dst, "pose_" + sys.argv[6], rows)
        save(dst, "seed_axes_" + sys.argv[6], q.axes)
    import json

    result["replay"] = q.replay
    print(json.dumps(result, allow_nan=False))
