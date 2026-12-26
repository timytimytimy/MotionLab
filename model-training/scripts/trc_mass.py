"""Cross-check T12 gravity using only masses distal to the pivot in the contact model."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from trc_capacity import Captured, probe
from trc_native import Load


def group(m, body):
    chain = []
    while body:
        chain.append(m.body(body).name)
        body = m.body_parentid[body]
    if "torso" not in chain:
        return "proximal"
    for side in "rl":
        if "clavicle_" + side in chain:
            return "arm_" + side
    if "neck" in chain or "head_attach" in chain:
        return "head"
    return "thorax"


def moment(pos, anchor, axis, mass, gravity):
    return -mass * (np.cross(pos - anchor, gravity) @ axis)


class Parts(Load):
    def load_start(self, m, d):
        super().load_start(m, d)
        mj.mj_forward(m, d)
        j = m.joint("T12_L1_FE")
        if m.body(j.bodyid[0]).name != "torso" or np.any(d.qvel):
            raise ValueError("pivot")
        tags = np.array([group(m, k) for k in range(m.nbody)])
        self.rows = []
        total = 0.0
        for tag in ["thorax", "head", "arm_r", "arm_l", "proximal"]:
            keep = tags == tag
            weights = m.body_mass[keep]
            mass = weights.sum()
            center = weights @ d.xipos[keep] / mass
            vec = center - d.xanchor[j.id]
            part = (
                moment(center, d.xanchor[j.id], d.xaxis[j.id], mass, m.opt.gravity)
                if tag != "proximal"
                else 0
            )
            self.rows.append(
                {
                    "part": tag,
                    "mass_kg": mass,
                    "relative_x_m": vec[0],
                    "relative_y_m": vec[1],
                    "relative_z_m": vec[2],
                    "gravity_Nm": part,
                }
            )
            total += part
        np.testing.assert_allclose(total, d.qfrc_bias[j.dofadr[0]], atol=1e-8, rtol=0)
        np.testing.assert_allclose(
            sum(r["mass_kg"] for r in self.rows), m.body_mass.sum(), atol=1e-9, rtol=0
        )
        raise Captured()


if __name__ == "__main__":
    folder, lib, source, dest = map(Path, sys.argv[1:])
    rows = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Parts()
        try:
            probe(folder, str(lib), source / f"dev01_{i}.npz", f, 0.5, audit=audit)
        except Captured:
            rows.extend(dict(frame=f, **r) for r in audit.rows)
        else:
            raise RuntimeError("missing probe")
    save(dest, "mass", rows)
