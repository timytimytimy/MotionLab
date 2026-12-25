"""CPU counterpart of the pinned 100 Hz tracking interface. Never updates weights."""

import numpy as np
import torch
from body_cpu import mj
from contact_ports import Ports
from muscle_supermimic.utils.rotations import mat_to_quat, quat_to_mat


class Native:
    def __init__(self, m, kin, state):
        self.m = m
        self.kin = kin
        self.feet = [m.body(n).id for n in ("calcn_r", "toes_r", "calcn_l", "toes_l")]
        self.floor = m.geom("floor").id
        if (
            m.opt.timestep != 0.002
            or m.opt.integrator != 0
            or m.na != 354
            or m.nu != 354
            or m.nq != 89
        ):
            raise ValueError("model")
        p, R, v, w, q, qd = state
        Rb = R @ kin.R_off.T
        quat = mat_to_quat(Rb)
        full, vel = kin.full_joint_state(q, qd)
        self.batch = []
        for i in range(len(p)):
            d = mj.MjData(m)
            d.qpos[:] = np.r_[p[i], quat[i], full[i]]
            d.qvel[:] = np.r_[v[i], Rb[i].T @ w[i], vel[i]]
            d.act[:] = 0
            mj.mj_forward(m, d)
            self.batch.append(d)

    def forces(self, d):
        f = np.zeros(4)
        buf = np.zeros(6)
        for i, c in enumerate(d.contact):
            if self.floor not in c.geom or c.efc_address < 0:
                continue
            k = int(c.geom[0] == self.floor)
            b = self.m.geom_bodyid[c.geom[k]]
            if b in self.feet:
                mj.mj_contactForce(self.m, d, i, buf)
                f[self.feet.index(b)] += (2 * k - 1) * (
                    c.frame.reshape(3, 3).T @ buf[:3]
                )[2]
        return abs(f)

    def step(self, a, *, record=False):
        if (
            a.shape != (len(self.batch), self.m.nu)
            or not torch.isfinite(a).all()
            or (a < 0).any()
            or (a > 1).any()
        ):
            raise ValueError("invalid excitation")
        self.windows = []
        if record:
            groups = {
                b: (np.flatnonzero(self.m.geom_bodyid == b).tolist(), [self.floor])
                for b in self.feet
            }
            meter = Ports(self.m, groups)
        for d, u in zip(self.batch, a.numpy(), strict=True):
            d.ctrl[:] = u
            t = d.time
            if record:
                meter.reset()
                for _ in range(5):
                    mj.mj_step(self.m, d)
                    meter.observe(d)
                np.testing.assert_allclose(
                    abs(meter.last[:, 2]), self.forces(d), atol=1e-8
                )
                self.windows.append(meter.result(5))
            else:
                mj.mj_step(self.m, d, nstep=5)
            if abs(d.time - t - 0.01) > 1e-10 or any(z.number for z in d.warning):
                raise ValueError("simulator warning or reset")
        return self.read()

    def read(self):
        def stack(fn):
            return torch.tensor(
                np.stack([fn(d) for d in self.batch]), dtype=torch.float32
            )

        x = stack(lambda d: d.qpos)
        v = stack(lambda d: d.qvel)
        Rb = quat_to_mat(x[:, 3:7])
        ids = self.kin.info.indep_ids
        return (
            x[:, :3],
            Rb @ self.kin.R_off,
            v[:, :3],
            (Rb @ v[:, 3:6, None]).squeeze(-1),
            x[:, self.m.jnt_qposadr[ids]],
            v[:, self.m.jnt_dofadr[ids]],
            stack(lambda d: d.act[self.m.actuator_actadr]),
            stack(self.forces),
        )

    def positions(self, names):
        ids = [self.m.body(n).id for n in names]
        out = []
        for d in self.batch:
            mj.mj_kinematics(self.m, d)
            out.append(d.xpos[ids].copy())
        return torch.as_tensor(np.stack(out), dtype=torch.float32)
