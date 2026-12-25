"""Reconcile initial free-base equilibrium with native soft-contact inverse dynamics."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from knee_native import probe
from knee_transfer import Trial
from native_report import save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def align(m, d):
    initial = d.qpos.copy()
    if np.any(d.qvel) or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("static free base required")
    source = Rotation.from_quat(np.roll(initial[3:7], -1))
    scratch = mj.MjData(m)
    scratch.qpos[:] = initial
    floor = m.geom("floor").id

    def balance(x):
        scratch.qpos[2] = initial[2] + x[0]
        rot = Rotation.from_rotvec([x[1], x[2], 0]) * source
        scratch.qpos[3:7] = np.roll(rot.as_quat(), 1)
        scratch.qacc[:] = 0
        mj.mj_inverse(m, scratch)
        return scratch.qfrc_inverse[:6].copy()

    old = balance(np.zeros(3))
    fit = least_squares(balance, np.zeros(3), xtol=1e-13, ftol=1e-13, gtol=1e-13)
    residual = balance(fit.x)
    if not fit.success or np.max(abs(residual)) > 1e-6:
        raise ValueError(("root equilibrium", fit.x, residual))
    d.qpos[:7] = scratch.qpos[:7]
    n = sum(floor in c.geom and c.efc_address >= 0 for c in scratch.contact)
    return {
        "pre_force_N": np.linalg.norm(old[:3]),
        "pre_moment_Nm": np.linalg.norm(old[3:]),
        "dz_mm": 1000 * fit.x[0],
        "roll_deg": np.degrees(fit.x[1]),
        "pitch_deg": np.degrees(fit.x[2]),
        "post_force_N": np.linalg.norm(residual[:3]),
        "post_moment_Nm": np.linalg.norm(residual[3:]),
        "inverse_contacts": n,
        "max_depth_mm": max(-1000 * c.dist for c in scratch.contact if floor in c.geom),
    }


class Loaded(Trial):
    def load_start(self, m, d):
        self.audit = align(m, d)
        scratch = mj.MjData(m)
        scratch.qpos[:] = d.qpos
        mj.mj_inverse(m, scratch)
        self.wrench = []
        self.ids = []
        for i, c in enumerate(scratch.contact):
            if m.geom("floor").id not in c.geom:
                continue
            local = np.zeros(6)
            mj.mj_contactForce(m, scratch, i, local)
            force = local[:3] @ c.frame.reshape(3, 3)
            if c.geom[1] == m.geom("floor").id:
                force = -force
            self.wrench.append(force[[2, 0, 1]])
            self.ids.append(tuple(c.geom))
        self.wrench = np.array(self.wrench)
        self.audit["inverse_tangent_N"] = np.linalg.norm(
            self.wrench[:, 1:], axis=1
        ).sum()

    def support(self, d, *args):
        super().support(d, *args)
        if self.ids != [tuple(c.geom) for c in d.contact if self.floor in c.geom]:
            raise ValueError("contact mismatch")
        if self.mode == "inverse":
            np.testing.assert_allclose(self.wrench[:, 1:], 0, atol=1e-8)
            self.x = self.wrench[:, 0]

    def __call__(self, *args):
        mode = self.mode
        if mode == "inverse":
            self.mode = "fixed"
        super().__call__(*args)
        self.mode = mode


def run(folder, lib, mode, ms):
    audit = Loaded(mode)
    stats, _ = probe(folder, lib, ms, 90, True, True, equilibrium="static", audit=audit)
    return [dict(**row, **audit.audit) for row in audit.report(stats)]


if __name__ == "__main__":
    folder, lib, out, mode, ms = sys.argv[1:]
    save(
        Path(out), "loaded_" + mode + "_" + ms, run(Path(folder), lib, mode, float(ms))
    )
