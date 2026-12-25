"""Evaluate predictive plate/ground contact and measure rod drift in distal carpal frame."""

import json
import sys
from pathlib import Path

import numpy as np
from wrist_dynamics import Exact, trial


def observe(ex, s, ms, kg, release):
    trace = []

    def record(m, d, t, forces):
        if t % 10 != 0:
            return
        b = d.body("capitate_" + s)
        R = b.xmat.reshape(3, 3)
        p = R.T @ (d.geom("rod").xpos - b.xpos)
        digits = np.zeros(6)
        ground = 0.0
        for c, F in zip(d.contact, forces):
            bodies = m.geom_bodyid[c.geom]
            if m.body("load").id not in bodies:
                continue
            i = int(bodies[0] == m.body("load").id)
            name = m.body(bodies[i]).name
            if bodies[i] == 0:
                ground += F[2] * (1 - 2 * i)
                continue
            digit = (
                1
                if "thumb" in name or name.startswith("firstmc")
                else int(name[0])
                if name[0] in "2345"
                else 0
            )
            digits[digit] += F @ c.frame[:3]
        trace.append(
            dict(
                t=t,
                ground=ground,
                normal=digits.sum(),
                digits=digits.tolist(),
                p_mm=(p * 1000).tolist(),
                z_mm=1000 * d.geom("rod").xpos[2],
            )
        )

    r = trial(ex, s, kg, ms, "dual", release=release, swept=True, observer=record)
    return dict(**r, telemetry=trace)


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for s in sys.argv[2]:
        for ms in (2, 1, 0.5):
            for kg, release in [(10, False), (5, True), (5, False)]:
                print(
                    json.dumps(observe(ex, s, ms, kg, release), allow_nan=False),
                    flush=True,
                )
