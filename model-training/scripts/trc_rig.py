"""Reusable static geometry and nonlinear force evaluations; exact phase-space starts only."""

import mujoco as mj
import numpy as np
from body_cpu import thumb_probes
from body_rollout import Body, Exact, arms, install
from joint_start import Bank, Joint
from knee_support import Audit
from lumbar_image import install_image
from native_contact import wrist
from trc_balance import balanced
from trc_capacity import capacity
from trc_ranges import violations
from trc_swap import collect, family, mapping
from trc_thumb import Thumb

FRAMES = (240, 654, 1080, 1496, 1911)


class Rig:
    def __init__(self, folder, lib, source, *, thumb=False):
        self.folder, self.source = folder, source
        self.bank = collect(folder, source)
        self.b = b = Body(folder, lib, "chart")
        b.fiber_start = "static"
        self.extra = e = Joint(folder)
        e.include_levator = True

        def hook(s):
            wrist(s)
            e.add(s)
            if thumb:
                thumb_probes(s, folder)

        self.ex = ex = Exact(folder, free_shoulders="chart", probe_hook=hook)
        install(ex)
        self.m = m = ex.m
        install_image(m, folder)
        m.opt.timestep = 0.0005
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        m.opt.disableflags |= int(mj.mjtDisableBit.mjDSBL_ACTUATION)
        self.d = mj.MjData(m)
        self.thumb = Thumb(m, folder) if thumb else None
        e.ids = [m.tendon(n).id for n in e.forces]
        labels = list(e.forces)
        for side in "rl":
            ix = np.array([i for i, n in enumerate(labels) if n.endswith("_" + side)])
            bank = Bank(folder, [labels[i][6:-2] for i in ix])
            if bank.verify() > 1e-4:
                raise ValueError("shoulder")
            e.banks.append((ix, bank))
        self.keep = np.array(
            [family(n) not in ("IL_R", "LTpT_R", "LTpT_T") for n in b.case.names]
        )
        if sum(self.keep) != 358 or len(labels) != 22:
            raise ValueError("layout")
        self.ids = np.array(b.ids)[self.keep]
        self.idx = {n: int(m.joint(n).qposadr[0]) for n in ex.names}
        self.names = ex.names
        self.floor = m.geom("floor").id
        self.start = np.r_[np.zeros(358), np.full(62, 0.01)]
        if thumb:
            self.start = np.r_[self.start, np.zeros(8)]
        self.end = np.ones(len(self.start))

    def read(self, f):
        self.frame = f
        with np.load(self.source / f"dev01_{FRAMES.index(f) + 1}.npz") as raw:
            if raw["allow_training"] or raw["frames"].tolist() != [f]:
                raise ValueError("frame")
            self.original = raw["qpos"][0]
        keys, self.R, self.lo, _ = self.bank[f, 0]
        self.hi = self.bank[f, 1][2]
        inv = {v: k for k, v in mapping("torso")[1].items()}
        self.dofs = np.array([self.m.joint(inv[n]).dofadr[0] for n in keys])
        return self.original.copy()

    def forward(self, q, align=False):
        m, d = self.m, self.d
        mj.mj_resetData(m, d)
        d.qpos[:7] = q[:7]
        pose = {n: q[i] for n, i in self.idx.items()}
        B = self.ex.forward(d, pose)
        np.testing.assert_allclose(d.qpos, q, atol=1e-9, rtol=0)
        if list(violations(m, d.qpos)):
            raise ValueError("angle range")
        if align:
            self.adjust = balanced(m, d)
            B = self.ex.forward(d, pose)
        if not np.array_equal(
            d.qpos[m.jnt_qposadr[[m.dof_jntid[k] for k in self.dofs]]],
            self.original[m.jnt_qposadr[[m.dof_jntid[k] for k in self.dofs]]],
        ):
            raise ValueError("donor changed")
        self.b.routes.apply(m, d)
        self.L = d.actuator_length[self.b.ids].copy()
        self.extraL = d.ten_length[self.extra.ids].copy()
        self.P = P = np.column_stack([np.eye(m.nv)[:, :6], B])
        self.C = np.column_stack(
            [
                arms(m, d, P)[self.ids].T,
                (self.extra.matrix(m, d) @ P).T,
                P[self.dofs].T @ self.R,
            ]
        )
        if self.thumb:
            self.C = np.column_stack([self.C, (self.thumb.matrix(m, d) @ P).T])
        self.rhs = P.T @ (d.qfrc_bias - d.qfrc_passive)
        return d.qpos.copy()

    def force(self, act, donor=None):
        a = np.zeros(416)
        a[self.keep] = act[:358]
        out = self.b.equilibrate(self.L, a)[1][self.keep]
        extra = np.empty(22)
        for ix, bank in self.extra.banks:
            extra[ix] = bank.forces(self.extraL[ix], act[358 + ix])[:, 0]
        if donor is None:
            if np.array_equal(act, self.start):
                v = self.lo
            elif np.array_equal(act, self.end):
                v = self.hi
            else:
                raise ValueError("need donor")
        else:
            v = donor(act[380:420])
        result = np.r_[out, extra, v]
        if self.thumb:
            result = np.r_[
                result,
                self.thumb.forces(
                    self.d.ten_length[self.thumb.ids], np.zeros(8), act[420:]
                ),
            ]
        return result

    def endpoint(self):
        self.low = self.force(self.start)
        self.high = self.force(self.end)
        self.M = self.C * (self.high - self.low)
        self.target = self.rhs - self.C @ self.low

    def full(self, q):
        pose = self.forward(q, True)
        self.endpoint()
        audit = Audit()
        audit.support(self.d, self.P, None, None, None, None)
        self.G = audit.inside
        self.weights = None

        def dual(w, bound):
            self.weights = w

        val, _ = capacity(self.G, self.M, self.target, witness=dual)
        return pose, val
