"""Two prospective alignment rules. Do not optimize the offset on the test result."""

import json
import sys
from pathlib import Path

import numpy as np
from wrist_dynamics import Exact, Wrist, control, model, run


def test(ex, s, ms, rule, kg=10, draw=None):
    chart = Wrist(ex, s)
    m = model(s, kg, wrist=True, chart=chart)
    offset = []

    def centre(m, d, p):
        if rule == "bones":
            x = np.mean([d.body(k + "proxph_" + s).xpos[0] for k in "25"]) - p[0]
        elif rule == "preload":
            # Supplied from an independent stationary grasp below.
            x = estimated
        else:
            raise ValueError(rule)
        offset.append(x)
        return x

    def execute(observer=None, init=None):
        return run(
            m,
            s,
            ms,
            feedback=control(m, s, chart),
            chart=chart,
            swept=True,
            centre=init,
            wrench_observer=observer,
            record=draw if init else None,
        )

    if rule == "preload":

        class EndPreload(Exception):
            pass

        samples = []

        def pre(m, d, t, forces):
            if t >= 300:
                raise EndPreload
            if t < 250:
                return
            for c, F in zip(d.contact, forces):
                if m.geom("rod").id in c.geom:
                    samples.append((c.pos[0] - d.geom("rod").xpos[0], F @ c.frame[:3]))

        try:
            execute(pre)
        except EndPreload:
            pass
        x, w = np.array(samples).T
        estimated = x @ w / w.sum()
    tilt = []

    def watch(m, d, t, forces):
        if t >= 300:
            tilt.append(np.degrees(np.arcsin(abs(d.geom("rod").xmat[8]))))

    r = execute(watch, centre)
    return dict(rule=rule, kg=kg, offset_mm=1000 * offset[0], peak_tilt=max(tilt), **r)


if __name__ == "__main__":
    ex = Exact(Path(sys.argv[1]))
    for ms in (2, 1, 0.5):
        for rule in ("bones", "preload"):
            for kg in (10, 5):
                print(json.dumps(test(ex, sys.argv[2], ms, rule, kg)), flush=True)
