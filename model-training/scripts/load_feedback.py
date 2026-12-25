"""One control interval delayed rod/hand contact generalized force. No applied wrist torque."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from wrist_dynamics import Exact, Wrist, control, model, run


def check(ex, s, ms, kg):
    chart = Wrist(ex, s)
    m = model(s, kg, wrist=True, chart=chart)
    reaction = np.zeros(m.nv)
    pending = []
    log = []
    solve = control(m, s, chart, reaction)

    def feedback(m, d):
        if pending:
            reaction[:] = np.mean(pending, axis=0)
            pending.clear()
        solve(m, d)
        log.append(np.linalg.norm((chart.P.T @ reaction)[1:3]))

    def observe(m, d, t, forces):
        joint = np.zeros(m.nv)
        for c, F in zip(d.contact, forces):
            rod = m.geom("rod").id
            if rod not in c.geom:
                continue
            k = int(c.geom[0] == rod)
            J = np.empty((3, m.nv))
            # mj_jac uses the same pre-step kinematics as the impulse solve.
            mj.mj_jac(m, d, J, None, c.pos, int(m.geom_bodyid[c.geom[k]]))
            joint += J.T @ F * (2 * k - 1)
        pending.append(joint)

    return dict(
        kg=kg,
        **run(
            m,
            s,
            ms,
            feedback=feedback,
            chart=chart,
            swept=True,
            wrench_observer=observe,
        ),
        peak_reaction_Nm=max(log),
    )


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for ms in (2, 1, 0.5):
        for kg in (10, 5):
            print(
                json.dumps(check(ex, sys.argv[2], ms, kg), allow_nan=False), flush=True
            )
