"""Reconstruct local SC/AC coordinate motion from discrete force balance."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, SC
from native_report import save
from shoulder_pulse import run

KEYS = [
    "applied",
    "passive",
    "bias",
    "joint_limit",
    "equality",
    "contact",
    "friction",
    "root_linear",
    "root_angular",
    "spine",
    "distal",
    "integration",
]


class Audit:
    def __init__(self):
        self.parts = []
        self.poses = []
        self.error = 0.0
        self.world = []

    def before(self, ex, d, t):
        m = ex.m
        if not self.poses:
            self.ids = []
            self.parents = []
            self.pos = []
            for side in "rl":
                ids = [m.joint(n + "_" + side).id for n in SC + AC]
                self.ids.append(m.jnt_dofadr[ids])
                self.pos.append(m.jnt_qposadr[ids])
                b = m.body("torso").id
                chain = []
                while b:
                    chain.extend(np.flatnonzero(m.dof_bodyid == b))
                    b = m.body_parentid[b]
                self.parents.append(np.array(chain))
            self.poses.append(d.qpos[self.pos].copy())
            if np.any(d.qvel):
                raise ValueError("nonzero initial speed")
        self.v = d.qvel.copy()

    def frame(self, d):
        self.world.append(
            [
                d.body(n).xmat.reshape(3, 3).copy()
                for n in ("torso", "scapula_r", "scapula_l")
            ]
        )

    def after(self, m, d, t):
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        np.testing.assert_allclose(
            M @ d.qacc, d.qfrc_smooth + d.qfrc_constraint, atol=1e-6, rtol=0
        )
        tau = [d.qfrc_applied, d.qfrc_passive, -d.qfrc_bias]
        typ = d.efc_type
        for mask in [np.isin(typ, [3, 4]), typ == 0, typ >= 5, np.isin(typ, [1, 2])]:
            u = np.empty(m.nv)
            mj.mj_mulJacTVec(m, d, u, d.efc_force * mask)
            tau.append(u)
        np.testing.assert_allclose(np.sum(tau, axis=0), M @ d.qacc, atol=1e-6, rtol=0)
        h = m.opt.timestep
        actual = (d.qvel - self.v) / h
        residual = M @ (actual - d.qacc)
        pair = []
        for ix, up in zip(self.ids, self.parents):
            if (
                not set(range(6)).issubset(up)
                or m.jnt_type[0] != mj.mjtJoint.mjJNT_FREE
            ):
                raise ValueError("base")
            rest = np.setdiff1d(np.arange(m.nv), np.r_[ix, up])
            forces = np.vstack(
                [
                    np.asarray(tau)[:, ix],
                    -M[ix, :3] @ actual[:3],
                    -M[ix, 3:6] @ actual[3:6],
                    -M[np.ix_(ix, up[up >= 6])] @ actual[up[up >= 6]],
                    -M[np.ix_(ix, rest)] @ actual[rest],
                    residual[ix],
                ]
            )
            local = np.linalg.solve(M[np.ix_(ix, ix)], forces.T).T
            self.error = max(self.error, np.max(abs(local.sum(axis=0) - actual[ix])))
            pair.append(local)
        self.parts.append(pair)
        self.poses.append(d.qpos[self.pos].copy())

    def displacement(self, ms):
        out = (
            np.cumsum(np.cumsum(np.array(self.parts), axis=0), axis=0)
            * (ms * 0.001) ** 2
        )
        q = np.array(self.poses)
        np.testing.assert_allclose(out.sum(axis=2), q[1:] - q[0], rtol=0, atol=1e-8)
        return out


def probe(folder, lib, ms):
    base = Audit()
    names, start, _, _, _, _ = run(folder, lib, ms, audit=base)
    u = np.tile(start, (3, 1))
    idx = names.index("probe_TrapeziusScapula_M_r")
    u[1, idx] = 0 if start[idx] > 0.5 else 1
    test = Audit()
    run(folder, lib, ms, (names, u), audit=test)
    delta = np.rad2deg(test.displacement(ms) - base.displacement(ms))
    from scipy.spatial.transform import Rotation

    world = np.array(test.world) @ np.array(base.world).swapaxes(-1, -2)
    angles = np.rad2deg(
        Rotation.from_matrix(world.reshape(-1, 3, 3)).magnitude()
    ).reshape(-1, 3)
    for t in (15, 20, 25, 30):
        for side, values in zip("rl", delta[round(t / ms) - 1]):
            for n, row in zip(SC + AC, values.T):
                yield dict(
                    ms=ms,
                    t_ms=t,
                    side=side,
                    axis=n,
                    total_deg=sum(row),
                    torso_world_deg=angles[round(t / ms), 0],
                    blade_world_deg=angles[round(t / ms), 1 if side == "r" else 2],
                    **dict(zip(KEYS, row, strict=True)),
                )


if __name__ == "__main__":
    folder, lib, dest, ms = sys.argv[1:]
    save(Path(dest), "balance_" + ms, list(probe(Path(folder), lib, float(ms))))
