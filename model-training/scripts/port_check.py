"""Compare every substep with measurement at the end of the control interval."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from contact_ports import Ports, cop
from native_report import save
from plate_reference import fixture


def drop(mm, ms):
    m, d = fixture(mm, ms, True)
    p = Ports(m, {"plates": ([2, 3], [0]), "floor": ([0], [2, 3])})
    h = m.opt.timestep
    total = 0.0
    stale = 0.0
    peak = 0.0
    diff = 0.0
    n = round(0.01 / h)
    for k in range(50):
        p.reset()
        for i in range(n):
            mj.mj_step(m, d)
            p.observe(d)
        impulse, mean, max_force = p.result(n)
        np.testing.assert_allclose(impulse[0], -impulse[1], atol=1e-10)
        total += impulse[0, 2]
        stale += p.last[0, 2] * 0.01
        peak = max(peak, max_force[0])
        diff = max(diff, abs(mean[0, 2] - p.last[0, 2]))
        if abs(total - 10 * (d.qvel[2] + 9.81 * d.time)) > 1e-7:
            raise ValueError("momentum")
    return dict(
        height_mm=mm,
        step_ms=ms,
        impulse_Ns=total,
        endpoint_Ns=stale,
        peak_N=peak,
        worst_window_N=diff,
        error_Ns=abs(total - 10 * (d.qvel[2] + 9.81 * d.time)),
    )


def offset():
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
        <body pos=".17 -.09 .05"><freejoint/><geom type="box" size=".06 .04 .05" mass="10" condim="6"/></body></worldbody></mujoco>""")
    d = mj.MjData(m)
    ports = {"weight": ([1], [0])}
    shift = (0.07, 0.06, 0.0)
    a, b = Ports(m, ports), Ports(m, ports, shift)
    for i in range(500):
        mj.mj_step(m, d)
        if i >= 450:
            a.observe(d)
            b.observe(d)
    f, g = [p.result(50)[1][0] for p in (a, b)]
    np.testing.assert_allclose(cop(f, 1), [0.17, -0.09], atol=1e-7)
    np.testing.assert_allclose(cop(g, 1, shift), cop(f, 1), atol=1e-8)
    np.testing.assert_allclose(f[:3], [0, 0, 98.1], atol=1e-5)
    return dict(Fz=f[2], Mx=f[3], My=f[4], cop_x=cop(f, 1)[0], cop_y=cop(f, 1)[1])


if __name__ == "__main__":
    save(Path(sys.argv[1]), "offset", [offset()])
    save(
        Path(sys.argv[1]),
        "windows",
        [drop(h, s) for h in (0, 10, 25, 50, 100, 150, 200) for s in (1, 0.5, 0.25)],
    )
