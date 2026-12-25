"""Identify the active normal and joint-limit equation at maximum overlap."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change
from floor_grip import model, run
from native_report import save


def probe(m, side, ms, tag):
    peak = {}

    def observe(m, d, t, f):
        if not d.ncon:
            return
        rod = m.geom("rod").id
        for c in d.contact:
            if rod not in c.geom or c.dist >= peak.get("distance", 0):
                continue
            i = c.efc_address
            if i < 0:
                continue
            a = np.empty(d.nefc)
            mj.mj_mulJacVec(m, d, a, d.qacc)
            K, B, D, _ = d.efc_KBIP[i]
            rel = d.efc_pos[i] - d.efc_margin[i]
            np.testing.assert_allclose(
                d.efc_aref[i], -K * D * rel - B * d.efc_vel[i], atol=1e-7
            )
            g = next(int(k) for k in c.geom if k != rod)
            j = np.zeros(d.nefc)
            j[i] = 1
            v = np.empty(m.nv)
            mj.mj_mulJacTVec(m, d, v, j)
            x = np.zeros((1, m.nv))
            mj.mj_solveM(m, d, x, v[None])
            fn = d.efc_force[i]
            R = d.efc_R[i]
            peak.update(
                mode=tag,
                side=side,
                step_ms=ms,
                t_ms=t,
                distance=c.dist,
                body=m.body(m.geom_bodyid[g]).name,
                geom=m.geom(g).name,
                margin=d.efc_margin[i],
                normal_N=fn,
                R=R,
                impedance=D,
                exact_inverse_mass=x[0] @ v,
                nominal_inverse_mass=D * R / (1 - D),
                normal_acc=a[i],
                ref_acc=d.efc_aref[i],
                spring_acc=-K * D * rel,
                damping_acc=-B * d.efc_vel[i],
                regularizer_acc=fn * R,
                residual=a[i] - d.efc_aref[i] + fn * R,
                state=int(d.efc_state[i]),
                iterations=max(d.solver_niter),
            )

    row = run(m, side, ms, hard=False, ellipse=True, wrench_observer=observe)
    np.testing.assert_allclose(row["peak_contact_mm"], -1000 * peak["distance"])
    return peak


if __name__ == "__main__":
    side = sys.argv[2]
    rows = []
    for geo, rot, tag in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "shape_no_rotor"),
    ]:
        m = model(side, 5, wrist=True)
        change(m, geo, rot)
        for ms in (1, 0.25):
            rows.append(probe(m, side, ms, tag))
            save(Path(sys.argv[1]), "peak_" + side, rows)
