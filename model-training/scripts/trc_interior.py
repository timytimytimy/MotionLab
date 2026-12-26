"""Move off active arm limits without changing the wrist frame's bar axis or shaft pose."""

import mujoco as mj
import numpy as np
from scipy.optimize import minimize
from trc_rig import source_pose
from upper_common import limits
from upper_reach import JOINTS, endpoints


class Interior:
    def __init__(self, r):
        self.bounds = limits(r.folder)
        self.cache = {}
        self.audit = []

    def solve(self, r, f, deg, level, center, R):
        m, d = r.m, r.d
        pose = source_pose(r.ex, r.idx, d.qpos)
        for s, sign in zip("rl", [1, -1], strict=True):
            key = (deg, level, s)
            names = [j + "_" + s for j in JOINTS]
            ids = [r.ex.names.index(n) for n in names]
            lo, hi = np.array([self.bounds[n] for n in names]).T
            x0 = np.array([pose[n] for n in names]).clip(lo, hi)
            if key not in self.cache:

                def fit(y, names=names, ids=ids, s=s, sign=sign):
                    B = r.ex.forward(d, pose | dict(zip(names, y[:7], strict=True)))[
                        :, ids
                    ]
                    pts = endpoints(d, s)
                    blocks = []
                    for p in pts:
                        J = np.zeros((3, m.nv))
                        mj.mj_jac(m, d, J, None, p, m.body("capitate_" + s).id)
                        blocks.append(R.T @ J @ B)
                    jac = np.column_stack((np.vstack(blocks)[:5], np.zeros(5)))
                    return (
                        (pts - center) @ R - [[0, 0, sign * 0.48], [0, 0, sign * 0.30]]
                    ).ravel()[:5], jac

                def margin(y, lo=lo, hi=hi):
                    return np.r_[y[:7] - lo, hi - y[:7]] - y[7]

                result = minimize(
                    lambda y: -y[7],
                    np.r_[x0, 0.0],
                    method="SLSQP",
                    bounds=[*zip(lo, hi), (0.0, None)],
                    constraints=[
                        {
                            "type": "eq",
                            "fun": lambda y, fit=fit: fit(y)[0],
                            "jac": lambda y, fit=fit: fit(y)[1],
                        },
                        {"type": "ineq", "fun": margin},
                    ],
                    options={"ftol": 1e-11, "maxiter": 160},
                )
                if not result.success or min(margin(result.x)) < -1e-8:
                    raise ValueError((key, result.message))
                self.cache[key] = result.x[:7]
            x = self.cache[key]
            pose.update(zip(names, x, strict=True))
            r.ex.forward(d, pose)
            err = (
                np.linalg.norm(
                    (endpoints(d, s) - center) @ R
                    - [[0, 0, sign * 0.48], [0, 0, sign * 0.30]],
                    axis=1,
                ).max()
                * 1000
            )
            if err >= 0.001 or min(np.r_[x - lo, hi - x]) < -1e-8:
                raise ValueError((key, err))
            self.audit.append(
                {
                    "frame": f,
                    "chart": deg,
                    "level": level,
                    "side": s,
                    "err_mm": err,
                    "arm_margin_deg": np.degrees(min(np.r_[x - lo, hi - x])),
                    "max_change_deg": max(abs(np.degrees(x - x0))),
                }
            )
