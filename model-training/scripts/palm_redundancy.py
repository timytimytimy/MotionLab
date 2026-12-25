"""Diagnose fixed-wrist overconstraint using bounded minimum-norm retraction."""

import os, sys
from pathlib import Path
import numpy as np
import opensim as osim
import clarabel as cl
import scipy.sparse as sp
from kit_routes import inputs, Pair, save
from free_blade import KEYS, host, mj, Rotation, mesh, fcl
from blade_sweep import make


def project(J, r, z, seed, lo, hi):
    # Minimize correction to the original pose, not to the last linearization.
    n = len(z)
    eye = np.eye(n)
    cfg = cl.DefaultSettings()
    cfg.verbose = False
    sol = cl.DefaultSolver(
        sp.eye(n, format="csc"),
        -seed,
        sp.csc_matrix(np.vstack([J, eye, -eye])),
        np.r_[J @ z - r, hi, -lo],
        [cl.ZeroConeT(len(r)), cl.NonnegativeConeT(2 * n)],
        cfg,
    ).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        return None
    return np.clip(sol.x, lo, hi)


class Arm:
    def __init__(self, folder, side):
        self.p = p = Pair(folder, True)
        self.base = Pair(folder, False)
        self.side = side
        self.keys = keys = [k[:-1] + side for k in KEYS] + [
            k + "_" + side for k in self.base.keys[3:]
        ]
        self.bounds = np.array([p.bounds[p.keys.index(k[:-2])] for k in keys])
        self.arm = "capitate_" + side
        self.blade_name = "scapula_" + side
        m, d = p.m, p.d
        self.idx = [m.joint(k).qposadr[0] for k in keys]
        mask = np.isin(m.eq_obj2id, [m.joint(k).id for k in keys])
        self.masters = m.jnt_qposadr[m.eq_obj2id[mask]]
        self.dep = m.jnt_qposadr[m.eq_obj1id[mask]]
        self.coef = m.eq_data[mask, :5]
        self.curves = [
            (m.joint(k).qposadr[0], keys.index(master), fn)
            for k, (master, fn) in p.ex.curves.items()
            if master in keys
        ]
        if len(self.curves) != 4:
            raise ValueError("wrist")
        p.ex.forward(d, {})
        self.x0, self.R0 = host(d, self.blade_name)
        self.rib, _ = mesh(m, d, "torso_geom_13")
        self.blade, points = mesh(m, d, self.blade_name)
        self.sweep = make(
            m, side, keys, points, self.x0, self.rib, self.blade, self.clear
        )
        p.muscles = [p.o.getMuscles().get("BIClong")]

    def target(self, q):
        b = self.base
        b.ex.forward(
            b.d, {k + "_" + self.side: v for k, v in zip(b.keys, q, strict=True)}
        )
        self.x, self.R = host(b.d, self.arm)
        self.seed = np.r_[[b.d.joint(k).qpos[0] for k in self.keys[:10]], q[5:]]
        if max(abs(self.err(self.seed))) > 1e-8:
            raise ValueError("transfer")

    def update(self, z):
        m, d = self.p.m, self.p.d
        d.qpos[self.idx] = z
        d.qpos[self.dep] = m.qpos0[self.dep] + (
            self.coef
            * (d.qpos[self.masters] - m.qpos0[self.masters])[:, None] ** np.arange(5)
        ).sum(1)
        for i, j, fn in self.curves:
            d.qpos[i] = fn.calcValue(osim.Vector(1, float(z[j])))
        mj.mj_kinematics(m, d)

    def err(self, z):
        self.update(z)
        x, R = host(self.p.d, self.arm)
        return np.r_[x - self.x, Rotation.from_matrix(self.R.T @ R).as_rotvec()]

    def clear(self, z):
        self.update(z)
        x, R = host(self.p.d, self.blade_name)
        T = R @ self.R0.T
        self.blade.setTransform(fcl.Transform(T, x - T @ self.x0))
        return not fcl.collide(
            self.rib, self.blade, fcl.CollisionRequest(), fcl.CollisionResult()
        )

    def solve(self, mode):
        lo, hi = self.bounds.T.copy()
        seed = self.seed
        if mode == "fixed":
            lo[10:] = hi[10:] = np.clip(seed[10:], lo[10:], hi[10:])
        elif mode in ("preserve_flexion", "preserve_deviation"):
            j = 11 if mode == "preserve_flexion" else 10
            lo[j] = hi[j] = np.clip(seed[j], lo[j], hi[j])
        elif mode != "free":
            raise ValueError(mode)
        z = np.clip(seed, lo, hi)
        for step in range(24):
            r = self.err(z)
            if max(abs(r)) < 1e-9:
                return z
            h = 1e-6
            J = np.array(
                [
                    (self.err(z + u * h) - self.err(z - u * h)) / (2 * h)
                    for u in np.eye(12)
                ]
            ).T
            nxt = project(J, r, z, seed, lo, hi)
            if nxt is None:
                return None
            z = nxt
        return None


def audit(folder, files, side, mode):
    a = Arm(folder, side)
    err = hit = total = edges = bad = complete = 0
    worst = np.zeros(8)
    for m, Q in inputs(files):
        prev = None
        ok = True
        for q in Q[:, [m.joint(k + "_" + side).qposadr[0] for k in a.base.keys]]:
            total += 1
            a.target(q)
            z = a.solve(mode)
            if z is None:
                err += 1
                prev = None
                ok = False
                continue
            if not a.clear(z):
                hit += 1
                prev = None
                ok = False
                continue
            pose = dict(zip(a.keys, z, strict=True))
            a.p.ex.forward(a.p.d, pose)
            x, R = host(a.p.d, a.arm)
            dist = np.linalg.norm(x - a.x)
            turn = Rotation.from_matrix(a.R.T @ R).magnitude()
            if max(dist, turn) > 2e-8:
                raise ValueError("FK")
            B = host(a.p.d, a.blade_name)[1]
            H = host(a.p.d, "humerus_" + side)[1]
            L = a.p.source(np.array([pose[k + "_" + side] for k in a.p.keys]))[0]
            worst[:4] = np.maximum(
                worst[:4],
                [dist * 1e3, np.degrees(turn), *np.degrees(abs(z[10:] - a.seed[10:]))],
            )
            if prev is not None:
                v, b, h, l = prev
                edges += 1
                if a.sweep(v, z) != "separated":
                    bad += 1
                    ok = False
                worst[4:] = np.maximum(
                    worst[4:],
                    [
                        np.degrees(max(abs(v - z))),
                        np.degrees(Rotation.from_matrix(b.T @ B).magnitude()),
                        np.degrees(Rotation.from_matrix(h.T @ H).magnitude()),
                        1000 * abs(l - L),
                    ],
                )
            prev = z, B, H, L
        complete += int(ok)
    return dict(
        side=side,
        mode=mode,
        frames=total,
        no_solution=err,
        rib_hits=hit,
        edges=edges,
        bad_edges=bad,
        complete=complete,
        hand_mm=worst[0],
        hand_deg=worst[1],
        deviation_deg=worst[2],
        flexion_deg=worst[3],
        step_deg=worst[4],
        blade_deg=worst[5],
        humerus_deg=worst[6],
        long_mm=worst[7],
    )


if __name__ == "__main__":
    folder, out, side, mode = sys.argv[1:]
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(
        Path(out), "arm_" + side + "_" + mode, [audit(Path(folder), files, side, mode)]
    )
