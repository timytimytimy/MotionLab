"""Bounded pose search for geometry only. No added joint constraints in dynamics."""

import sys
from pathlib import Path

import numpy as np
from body_rollout import Body
from scapula_fit import AC, GH, SC, Exact, Fit, host, mj, save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from shoulder_seed import Transfer


def reach(folder, lib):
    fit = Fit(folder)
    b = Body(folder, lib, "chart")
    ex = Exact(folder, free_shoulders="chart")
    transfer = Transfer(folder, chart="source")
    m = ex.m
    d = mj.MjData(m)
    rng = np.random.default_rng(20261226)
    for deg in (5, 15, 30, 45, 60, 90):
        transfer.deg = deg
        pose = transfer(b, ex)
        for side in "rl":
            ex.forward(d, pose)
            name = "capitate_" + side
            X, Q = host(d, name)
            keys = [k + "_" + side for k in SC + AC + GH]
            idx = [m.joint(n).qposadr[0] for n in keys]
            low, high = np.stack([m.joint(n).range for n in keys]).T
            seed = d.qpos[idx].copy()
            mask = np.isin(m.eq_obj2id, [m.joint(n).id for n in keys])
            masters = m.jnt_qposadr[m.eq_obj2id[mask]]
            dep = m.jnt_qposadr[m.eq_obj1id[mask]]
            coeff = m.eq_data[mask, :5]
            if len(dep) < 5:
                raise ValueError("chart")

            def cost(z):
                d.qpos[idx] = z
                d.qpos[dep] = m.qpos0[dep] + (
                    coeff
                    * (d.qpos[masters] - m.qpos0[masters])[:, None] ** np.arange(5)
                ).sum(1)
                mj.mj_kinematics(m, d)
                x, R = host(d, name)
                return np.r_[
                    x - X,
                    Rotation.from_matrix(Q.T @ R).as_rotvec(),
                    fit.radius(fit.point(d, side, True)) - 1,
                ]

            best = None
            for z in [np.clip(seed, low, high), *rng.uniform(low, high, (3, 8))]:
                out = least_squares(
                    cost,
                    z,
                    bounds=(low, high),
                    max_nfev=150,
                    gtol=1e-11,
                    ftol=1e-11,
                    xtol=1e-11,
                )
                if best is None or out.cost < best.cost:
                    best = out
                if best.cost < 1e-17:
                    break
            new = best.x
            check = cost(new)
            ex.forward(d, {**pose, **dict(zip(keys, new, strict=True))})
            x, R = host(d, name)
            err = np.r_[
                x - X,
                Rotation.from_matrix(Q.T @ R).as_rotvec(),
                fit.radius(fit.point(d, side, True)) - 1,
            ]
            if max(abs(err - check)) > 1e-8:
                raise ValueError("independent FK")
            yield dict(
                deg=deg,
                side=side,
                hand_mm=1000 * np.linalg.norm(err[:3]),
                rotation_deg=np.rad2deg(np.linalg.norm(err[3:6])),
                surface_error=err[-1],
                margin_deg=np.degrees(min(min(new - low), min(high - new))),
                **dict(zip(SC + AC + GH, new, strict=True)),
            )


if __name__ == "__main__":
    save(Path(sys.argv[3]), "reach", list(reach(Path(sys.argv[1]), sys.argv[2])))
