"""Static support relaxation on original start contacts. No changes to the simulation."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from knee_native import probe
from knee_pairs import pairs
from knee_witness import Captured
from native_report import save
from scipy.optimize import linprog


def best(G, rhs, v):
    sol = linprog(-v, A_eq=G[:6], b_eq=rhs[:6], bounds=(0, None), method="highs")
    if not sol.success or max(abs(G[:6] @ sol.x - rhs[:6])) > 1e-6:
        raise ValueError(sol.message)
    return -sol.fun


class Audit:
    def support(self, d, P, G, x, gravity, passive):
        m = d.model
        blocks = []
        inside = []
        frames = []
        friction = []
        for c in d.contact:
            if m.geom("floor").id not in c.geom:
                continue
            J = np.zeros((3, m.nv))
            b = int(max(m.geom_bodyid[c.geom]))
            mj.mj_jac(m, d, J, None, c.pos, b)
            if c.dim != 3 or abs(abs(c.frame[2]) - 1) > 1e-8:
                raise ValueError(("not planar point friction", c.dim))
            if abs(c.friction[0] - c.friction[1]) > 1e-12:
                raise ValueError("anisotropic")
            frames.extend(J[[2, 0, 1]] @ P)
            friction.append(c.friction[:2].copy())
            for axis in (0, 1):
                for sign in (-1, 1):
                    inside.append((J[2] + sign * min(c.friction[:2]) * J[axis]) @ P)
            mu = max(c.friction[:2])
            for i in (-mu, mu):
                for j in (-mu, mu):
                    blocks.append((J[2] + i * J[0] + j * J[1]) @ P)
        self.frames = np.array(frames).T
        self.mu = np.array(friction)
        self.inside = np.array(inside).T
        self.G, self.Q, self.x, self.gravity, self.passive = (
            G,
            np.array(blocks).T,
            x,
            gravity,
            passive,
        )

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        rhs = self.gravity - self.passive
        np.testing.assert_allclose(
            target, (rhs - self.G @ self.x)[6:], rtol=0, atol=1e-8
        )
        M = A * (hi - lo)
        records = []
        muscles = []
        for i, j, gap, w in pairs(M, target - A @ lo):
            if gap <= 1e-6:
                continue
            ix = np.array([i, j])
            q = ix + 6
            gravity = w @ self.gravity[q]
            passive = w @ self.passive[q]
            support = w @ self.G[q] @ self.x
            base = w @ A[ix] @ lo
            active = np.maximum(w @ M[ix], 0).sum()
            for k, arm in enumerate(w @ A[ix]):
                if abs(arm) > 1e-10:
                    muscles.append(
                        {
                            "a": axes[i],
                            "b": axes[j],
                            "muscle": names[k],
                            "arm": arm,
                            "floor": arm * lo[k],
                            "increment": max(0, arm * (hi[k] - lo[k])),
                        }
                    )
            total = gravity - passive - base - active
            np.testing.assert_allclose(total - support, gap, atol=1e-8)
            row = {
                "a": axes[i],
                "b": axes[j],
                "gravity": gravity,
                "passive": passive,
                "muscle_floor": base,
                "max_increment": active,
                "support": support,
                "fixed_gap": gap,
            }
            for label, g in [("normal", self.G), ("square", self.Q)]:
                row[label + "_bound"] = total - best(g, rhs, w @ g[q])
                B = np.block([[g[:6], np.zeros((6, 436))], [g[q], M[ix]]])
                sol = linprog(
                    np.zeros(B.shape[1]),
                    A_eq=B,
                    b_eq=np.r_[rhs[:6], rhs[q] - A[ix] @ lo],
                    bounds=[(0, None)] * g.shape[1] + [(0, 1)] * 436,
                    method="highs",
                )
                if sol.status not in (0, 2):
                    raise ValueError(sol.message)
                row[label + "_possible"] = int(sol.success)
                if sol.success and row[label + "_bound"] > 1e-6:
                    raise ValueError("contradiction")
            records.append(row)
        legs = []
        for tag, prefix, n in [
            ("both_pairs", ("hip_adduction", "hip_rotation"), 4),
            ("hips", ("hip_",), 6),
            ("legs", ("hip_", "knee_", "ankle_", "subtalar_", "mtp_"), 14),
        ]:
            ix = np.array([i for i, name in enumerate(axes) if name.startswith(prefix)])
            if len(ix) != n:
                raise ValueError("axis layout")
            for label, g in [
                ("fixed", self.G),
                ("normal", self.G),
                ("diamond", self.inside),
                ("square", self.Q),
            ]:
                bounds = (
                    [(v, v) for v in self.x]
                    if label == "fixed"
                    else [(0, None)] * g.shape[1]
                )
                err, z = min_error(g, rhs, M, A @ lo, ix, bounds)
                legs.append(
                    {
                        "scope": tag,
                        "support": label,
                        "max_error": err,
                        "max_fraction": max(z[-436:]),
                        "normal_sum": sum(z[:-436]),
                    }
                )
        from support_cone import report

        keep = np.r_[np.arange(6), ix + 6]
        goal = rhs[keep] - np.r_[np.zeros(6), A[ix] @ lo]
        cones = list(
            report(
                self.frames[keep], self.mu, np.vstack([np.zeros((6, 436)), M[ix]]), goal
            )
        )
        raise Captured(records, legs, muscles, cones)


def min_error(g, rhs, M, floor, ix, bounds):
    q = ix + 6
    m = M.shape[1]
    B = np.column_stack([g[q], M[ix]])
    y = rhs[q] - floor[ix]
    h = np.vstack([B, -B])
    res = linprog(
        np.r_[np.zeros(B.shape[1]), 1.0],
        A_ub=np.column_stack([h, -np.ones(len(h))]),
        b_ub=np.r_[y, -y],
        A_eq=np.column_stack([g[:6], np.zeros((6, m + 1))]),
        b_eq=rhs[:6],
        bounds=bounds + [(0, 1)] * m + [(0, None)],
        method="highs",
    )
    if not res.success:
        raise ValueError(res.message)
    z = res.x[:-1]
    np.testing.assert_allclose(g[:6] @ z[:-m], rhs[:6], atol=1e-6, rtol=0)
    np.testing.assert_allclose(max(abs(B @ z - y)), res.fun, atol=1e-6, rtol=0)
    return res.fun, z


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    try:
        probe(
            Path(folder),
            lib,
            1,
            int(deg),
            True,
            True,
            equilibrium="static",
            audit=Audit(),
        )
    except Captured as record:
        save(Path(out), "support_" + deg, record.args[0])
        save(Path(out), "lower_" + deg, record.args[1])
        save(Path(out), "muscles_" + deg, record.args[2])
        save(Path(out), "cone_" + deg, record.args[3])
