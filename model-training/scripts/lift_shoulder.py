"""Measure shoulder sensitivity at a stationary bar without changing grip or feet."""

import sys
from pathlib import Path

import fcl
import numpy as np
from lift_capacity import matrices, prepare
from lift_ik import Fast
from lift_probe import reset
from lift_transfer import screen
from lift_wrist import setup
from native_report import save
from rib_blade import mesh
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation
from trc_arm_audit import axes
from trc_rig import source_pose
from trc_static_bar import balance
from upper_common import limits


def dlshift(r, v, seed, shift, bd, axis):
    m, d = r.m, r.d
    reset(r, v, seed)
    p = source_pose(r.ex, r.idx, d.qpos)
    fs = Fast(r)
    for side in "rl":
        names = [n for n in axes(r)[0] if n.endswith("_" + side)][:12]
        cap = d.body("capitate_" + side)
        pos = cap.xpos.copy()
        rot = cap.xmat.reshape(3, 3).copy()
        x0 = np.array([p[n] for n in names])
        lo, hi = np.array([bd[n] if n in bd else m.joint(n).range for n in names]).T
        margin = min(np.r_[x0 - lo, hi - x0])

        def con(x, names=names, cap=cap, pos=pos, rot=rot, x0=x0):
            p.update(zip(names, x))
            fs.forward(p)
            return np.r_[
                (cap.xpos - pos) * 10,
                Rotation.from_matrix(cap.xmat.reshape(3, 3) @ rot.T).as_rotvec(),
                x[axis] - x0[axis] - np.radians(shift),
            ]

        a = minimize(
            lambda x, x0=x0: 0.5 * np.sum((x - x0) ** 2),
            x0,
            jac=lambda x, x0=x0: x - x0,
            method="SLSQP",
            bounds=list(zip(lo + margin, hi - margin)),
            constraints=[{"type": "eq", "fun": con}],
            options={"ftol": 1e-11, "maxiter": 50},
        )
        if not a.success or max(abs(con(a.x))) > 1e-9:
            return
    fs.geometry().verify(p)
    return d.qpos.copy()


def main(folder, lib, source, root, out):
    r, sp = setup(folder, lib, source, 20)
    m, d = r.m, r.d
    eq = m.eq_data.copy()
    bounds = limits(folder)
    result = []
    terms = []
    with np.load(root / "station.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        for v in ("conventional", "sumo"):
            seed = z[v]
            reset(r, v, seed)
            ref = {
                n: np.r_[d.body(n).xpos, d.body(n).xmat].copy()
                for s in "rl"
                for n in ("capitate_" + s, "calcn_" + s, "toes_" + s)
            }
            for shift in (0, -10, -5, 5, 10):
                m.eq_data[:] = eq
                qi = seed if shift == 0 else dlshift(r, v, seed, shift, bounds, 4)
                if qi is None:
                    raise ValueError(("ik", v, shift))
                prepare(r, sp, v, qi)
                np.testing.assert_array_equal(qi[-7:], seed[-7:])
                delta = max(
                    max(abs(vec - np.r_[d.body(n).xpos, d.body(n).xmat]))
                    for n, vec in ref.items()
                )
                ribs = [
                    fcl.distance(
                        mesh(m, d, "torso_geom_13")[0],
                        mesh(m, d, "scapula_" + s)[0],
                        fcl.DistanceRequest(),
                        fcl.DistanceResult(),
                    )
                    for s in "rl"
                ]
                if (
                    not np.isfinite([delta, *ribs]).all()
                    or delta > 1e-8
                    or min(ribs) <= 0
                ):
                    raise ValueError("geometry")
                J, G = matrices(r, v, True)
                cols = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
                _, ix = axes(r)
                idx = ix[np.r_[0:5, 12:17]]
                for kg in (0, 20):
                    rec = screen(r, v, kg)
                    load = np.r_[-kg * m.opt.gravity, np.zeros(3)]
                    gap, _dual, w, err = balance(
                        r.M[idx], r.target[idx], cols[np.r_[idx, 90:96]], load
                    )
                    if abs(gap - rec["girdle_outer_Nm"]) > 1e-7:
                        raise ValueError("girdle")
                    result.append(
                        {
                            **rec,
                            "shift_deg": shift,
                            "rib_r_mm": 1000 * ribs[0],
                            "rib_l_mm": 1000 * ribs[1],
                            "pose_error": delta,
                            "dual_error": err,
                        }
                    )
                    if kg == 20:
                        for i, name in enumerate(r.extra.forces):
                            k = i + 358
                            weight = w @ r.C[idx, k]
                            terms.append(
                                {
                                    "variant": v,
                                    "shift_deg": shift,
                                    "name": name,
                                    "low_N": r.low[k],
                                    "high_N": r.high[k],
                                    "signed_low_Nm": -weight * r.low[k],
                                    "available_Nm": max(0, w @ r.M[idx, k]),
                                }
                            )
                print(
                    v, shift, min(ribs) * 1000, gap, rec["strict_outer_Nm"], flush=True
                )
                save(out, "shoulder", result)
                save(out, "donor", terms)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
