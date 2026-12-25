"""Audit free-base translation without perturbing the integrated state."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_session import Live
from joint_start import Joint
from native_contact import integrate
from native_report import save
from shoulder_seed import Transfer
from support_clock import Clock


def momentum(m, d):
    mass = m.body_subtreemass[1]
    J = np.zeros((3, m.nv))
    mj.mj_jacSubtreeCom(m, d, J, 1)
    mj.mj_subtreeVel(m, d)
    p = mass * d.subtree_linvel[1]
    np.testing.assert_allclose(p, mass * (J @ d.qvel), rtol=0, atol=1e-9)
    return p, mass * J


class Audit(Clock):
    def __init__(self):
        super().__init__()
        self.records = []
        self.last = None

    def before(self, ex, d, t):
        super().before(ex, d, t)
        m = ex.m
        if not self.records:
            if (
                m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
                or m.jnt_bodyid[0] != 1
                or np.any(m.dof_armature[:3])
                or m.body_subtreemass[0] != m.body_subtreemass[1]
            ):
                raise ValueError("isolated free base required")
            self.scratch = mj.MjData(m)
        self.p, self.J = momentum(m, d)
        if self.last is not None:
            np.testing.assert_allclose(self.p, self.last, atol=1e-9, rtol=0)
        self.v = d.qvel.copy()
        self.torque = d.qfrc_applied[m.joint("knee_angle_r").dofadr[0]]

    def after(self, m, d, t):
        super().after(m, d, t)
        h = m.opt.timestep
        z = self.scratch
        z.qpos[:] = d.qpos
        z.qvel[:] = d.qvel
        mj.mj_kinematics(m, z)
        mj.mj_comPos(m, z)
        mj.mj_comVel(m, z)
        self.last, J1 = momentum(m, z)
        ground = self.ports.last[:, :3].sum(0) if self.steps % self.n else None
        # Clock resets the port after each completed interval. Read the solved contacts independently.
        support = np.zeros(3)
        f = np.empty(6)
        for i, c in enumerate(d.contact):
            if self.floor in c.geom and c.efc_address >= 0:
                mj.mj_contactForce(m, d, i, f)
                support += (1 if c.geom1 == self.floor else -1) * (
                    f[:3] @ c.frame.reshape(3, 3)
                )
        if ground is not None:
            np.testing.assert_allclose(ground, support, rtol=0, atol=1e-8)
        weight = m.body_subtreemass[1] * m.opt.gravity
        external = h * (support + weight)
        delta = self.last - self.p
        root = h * (d.qfrc_applied[:3] + d.qfrc_passive[:3])
        solver = h * (self.J @ d.qacc + d.qfrc_bias[:3] - support) - root
        velocity = self.J @ (d.qvel - self.v - h * d.qacc)
        transport = (J1 - self.J) @ d.qvel - h * (d.qfrc_bias[:3] + weight)
        np.testing.assert_allclose(
            delta - external, root + solver + velocity + transport, atol=1e-9, rtol=0
        )
        self.records.append(
            np.array(
                [
                    delta,
                    h * support,
                    h * weight,
                    root,
                    solver,
                    velocity,
                    transport,
                    [0, 0, h * self.torque],
                ]
            )
        )


def run(folder, lib, ms, method):
    clock = Audit()
    j = Joint(folder)
    drive = Live(j, 3, method)
    gen = integrate(
        folder,
        lib,
        ms,
        "elliptic",
        30,
        j,
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        before_step=clock.before,
        observer=clock.after,
        excitation=drive,
        interactive=True,
    )
    try:
        next(gen)
        for i, u in enumerate(
            [np.ones(436), np.zeros(436), np.linspace(0.05, 0.95, 436)], 1
        ):
            k, _d, stop, end = gen.send(u)
            if stop or end != (i == 3) or k != clock.n * i:
                raise ValueError("invalid run")
            delta, g, w, root, solver, v, transport, tau = np.sum(
                clock.records[-clock.n :], axis=0
            )
            np.testing.assert_allclose(
                g[2],
                sum(r["impulse_Ns"] for r in clock.finish(i)[-2:]),
                atol=1e-9,
                rtol=0,
            )
            error = delta - g - w
            yield {
                "method": method,
                "ms": ms,
                "window": i,
                "support_N": 100 * g[2],
                "dp_z_Ns": delta[2],
                "support_z_Ns": g[2],
                "gravity_z_Ns": w[2],
                "defect_z_Ns": error[2],
                "defect_norm_Ns": np.linalg.norm(error),
                "other_root_z_Ns": root[2],
                "solver_z_Ns": solver[2],
                "velocity_z_Ns": v[2],
                "transport_z_Ns": transport[2],
                "knee_applied_Nms": tau[2],
            }
    finally:
        gen.close()


if __name__ == "__main__":
    folder, lib, out, ms, method = sys.argv[1:]
    save(Path(out), method + "_" + ms, list(run(Path(folder), lib, float(ms), method)))
