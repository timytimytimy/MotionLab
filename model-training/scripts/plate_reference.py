"""Remove the hand from the native short-bar fixture to distinguish impact from creep."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save


def fixture(mm, ms, elliptic):
    m = mj.MjModel.from_xml_string("""<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
    <body><freejoint/><geom type="cylinder" size=".0145 .13" mass="1" contype="0" conaffinity="0"/>
    <geom type="cylinder" size=".1 .01" pos="0 0 .115" mass="4.5"/>
    <geom type="cylinder" size=".1 .01" pos="0 0 -.115" mass="4.5"/>
    </body></worldbody></mujoco>""")
    m.opt.cone = int(elliptic)
    m.opt.timestep = ms / 1000
    d = mj.MjData(m)
    d.qpos[2] = 0.1 + mm / 1000
    d.qpos[3:] = [2**-0.5, 0, 2**-0.5, 0]
    return m, d


def drop(mm, ms, elliptic):
    m, d = fixture(mm, ms, elliptic)
    gaps = []
    for _ in range(round(1000 / ms)):
        mj.mj_step(m, d)
        dz = abs(d.geom_xmat[1, 8])
        gaps.append(1000 * (d.geom_xpos[1, 2] - 0.125 * dz - 0.1 * np.sqrt(1 - dz**2)))
    return dict(
        height_mm=mm, ms=ms, elliptic=elliptic, depth_mm=-min(gaps), final_mm=gaps[-1]
    )


if __name__ == "__main__":
    save(
        Path(sys.argv[1]),
        "plate",
        [
            drop(mm, ms, e)
            for mm in [0, 100]
            for ms in [1, 0.5, 0.25]
            for e in [False, True]
        ],
    )
