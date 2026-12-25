"""Audit native forces without writing state. Instantaneous reduction freezes other reactions."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_contact import native
from native_report import save
from native_shoulder import Extra


def derivatives(curves, n, x):
    parent, f = curves[n]
    u = os.Vector(1, x)
    g = curves[parent][1] if parent in curves else None
    if g is not None:
        for _ in range(5):
            u.set(0, u.get(0) - (g.calcValue(u) - x) / g.calcDerivative([0], u))
        if abs(g.calcValue(u) - x) > 1e-8:
            raise ValueError("inverse")
    first = g.calcDerivative([0], u) if g is not None else 1.0
    second = g.calcDerivative([0, 0], u) if g is not None else 0.0
    slope = f.calcDerivative([0], u) / first
    return slope, (f.calcDerivative([0, 0], u) - slope * second) / first**2


def reduce(M, rhs, J, dep, bias):
    # qdd = P udd + c, J qdd = -bias.
    keep = np.delete(np.arange(len(M)), dep)
    P = np.eye(len(M))[:, keep]
    P[dep] = -J[:, keep]
    c = np.zeros(len(M))
    c[dep] = -bias
    H = P.T @ M @ P
    projected = P @ np.linalg.solve(H, P.T @ (rhs - M @ c)) + c
    # Compare against a separately formed full KKT solve.
    K = np.block([[M, -J.T], [J, np.zeros((len(J), len(J)))]])
    full = np.linalg.solve(K, np.r_[rhs, -bias])
    if not np.allclose(projected, full[: len(M)], rtol=1e-8, atol=1e-7):
        raise ValueError("KKT")
    return projected, full[len(M) :], P


class Observer:
    def __init__(self, ms):
        self.ms = ms
        self.rows = []
        self.details = []

    def before(self, ex, d, t):
        self.v = d.qvel.copy()
        self.x = d.qpos.copy()
        self.ex = ex

    def after(self, m, d, t):
        ix = np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_EQUALITY)
        names = [m.joint(m.eq_obj1id[d.efc_id[i]]).name for i in ix]
        ix = np.array(
            [
                i
                for i, n in zip(ix, names)
                if n.startswith(("wrist_hand", "knee_angle_"))
            ]
        )
        if len(ix) != 18:
            raise ValueError("unexpected rows")
        ids = d.efc_id[ix]
        dep = m.jnt_dofadr[m.eq_obj1id[ids]]
        masters = m.eq_obj2id[ids]
        parent = m.jnt_dofadr[masters]
        names = [m.joint(i).name for i in m.eq_obj1id[ids]]
        power = d.efc_force[ix] * d.efc_vel[ix]
        post = np.zeros(d.nefc)
        mj.mj_mulJacVec(m, d, post, d.qvel)
        mid = 0.5 * (power + d.efc_force[ix] * post[ix])
        for i, n in enumerate(names):
            self.details.append(
                (n, power[i], d.efc_force[ix[i]], d.efc_vel[ix[i]], mid[i])
            )
        if t % 10 != 0 and t + self.ms != 500:
            return
        J = np.zeros((len(ix), m.nv))
        for k, i in enumerate(ix):
            vec = np.zeros(d.nefc)
            vec[i] = 1
            mj.mj_mulJacTVec(m, d, J[k], vec)
        np.testing.assert_allclose(J[:, dep], np.eye(len(ix)), atol=1e-12)
        np.testing.assert_allclose(J @ self.v, d.efc_vel[ix], atol=1e-9)
        x = self.x[m.jnt_qposadr[masters]]
        slopes, curv = np.array(
            [derivatives(self.ex.curves, n, v) for n, v in zip(names, x)]
        ).T
        np.testing.assert_allclose(J[np.arange(len(ix)), parent], -slopes, atol=1e-10)
        h = 1e-5
        slopes_fd = np.array(
            [
                (
                    derivatives(self.ex.curves, n, v + h)[0]
                    - derivatives(self.ex.curves, n, v - h)[0]
                )
                / (2 * h)
                for n, v in zip(names, x)
            ]
        )
        fd = float(max(abs(slopes_fd - curv)))
        bias = -curv * self.v[parent] ** 2
        M = np.empty((m.nv, m.nv))
        mj.mj_fullM(m, M, d.qM)
        net = d.qfrc_smooth + d.qfrc_constraint
        err = max(abs(M @ d.qacc - net))
        if err > 1e-5:
            raise ValueError(("force closure", err))
        rhs = net - J.T @ d.efc_force[ix]
        a, force, P = reduce(M, rhs, J, dep, bias)
        v = self.v.copy()
        v[dep] -= J @ v
        exact = abs(force @ (J @ v))
        if exact > 1e-8:
            raise ValueError("reaction power")
        self.rows.append(
            dict(
                ms=self.ms,
                t=t,
                fd=fd,
                native_W=sum(power),
                ideal_W=exact,
                closure=err,
                tangency=max(abs(J @ P).ravel()),
                constraint_acc=max(abs(J @ a + bias)),
                curvature=max(abs(bias)),
                wrist_delta_rad_s2=max(
                    abs(a[parent] - d.qacc[parent])[["wrist" in n for n in names]]
                ),
                knee_delta_rad_s2=max(
                    abs(a[parent] - d.qacc[parent])[["knee" in n for n in names]]
                ),
            )
        )

    def summary(self):
        for name in sorted(set(r[0] for r in self.details)):
            power, force, speed, mid = np.array(
                [r[1:] for r in self.details if r[0] == name]
            ).T
            if len(power) != round(500 / self.ms):
                raise ValueError("short run")
            yield dict(
                ms=self.ms,
                name=name,
                mid_J=sum(mid) * self.ms * 0.001,
                net_J=sum(power) * self.ms * 0.001,
                absolute_J=sum(abs(power)) * self.ms * 0.001,
                peak_W=max(abs(power)),
                peak_force_SI=max(abs(force)),
                peak_speed_SI=max(abs(speed)),
            )


def run(folder, lib, ms):
    o = Observer(ms)
    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        500,
        Extra(folder),
        before_step=o.before,
        observer=o.after,
    )
    return o, result


if __name__ == "__main__":
    ms = float(sys.argv[4])
    o, result = run(Path(sys.argv[1]), sys.argv[2], ms)
    dst = Path(sys.argv[3])
    if len(sys.argv) > 5:
        with Path(sys.argv[5]).open() as f:
            (old,) = [a for a in map(json.loads, f) if a["extra"] and a["ms"] == ms]
        np.testing.assert_array_equal(result["qpos"], old["qpos"])
    save(dst, "work" + sys.argv[4], list(o.summary()))
    save(dst, "local" + sys.argv[4], o.rows)
