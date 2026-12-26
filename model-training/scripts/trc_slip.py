"""Paired native NoSlip diagnostic only. Never change the default rig."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_report import save
from trc_dynamic import Spine, run
from trc_rig import FRAMES, Rig


def compare(folder, lib, source, root):
    r = Rig(folder, lib, source, thumb=True)
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    m, d = r.m, r.d
    orig = m.eq_data.copy()
    if m.opt.noslip_iterations != 0:
        raise ValueError("baseline")
    r.read(FRAMES[0])
    spine = Spine(r)
    for limit in [0, 20]:
        m.opt.noslip_iterations = limit
        for f in FRAMES:
            m.eq_data[:] = orig
            shear = []
            slip = []
            curve = []
            for row in run(r, spine, root, f, 0.5, 100):
                tang = 0.0
                peak = 0.0
                for j, c in enumerate(d.contact):
                    if r.floor not in c.geom or c.efc_address < 0:
                        continue
                    v = np.empty(6)
                    mj.mj_contactForce(m, d, j, v)
                    tang += np.linalg.norm(v[1:3])
                    peak = max(
                        peak,
                        np.linalg.norm(
                            d.efc_vel[c.efc_address + 1 : c.efc_address + 3]
                        ),
                    )
                shear.append(tang)
                slip.append(peak)
                curve.append(row["curve_mm"])
            yield {
                "frame": f,
                "noslip_iterations": limit,
                "first_shear_N": shear[0],
                "mean_shear_N": np.mean(shear),
                "peak_speed_mps": max(slip),
                "root_mm": row["root_mm"],
                "max_curve_mm": max(curve),
                "end_axes": row["axes"],
            }


if __name__ == "__main__":
    folder, lib, source, root, dest = map(Path, sys.argv[1:])
    rows = []
    for row in compare(folder, lib, source, root):
        rows.append(row)
        save(dest, "slip", rows)
