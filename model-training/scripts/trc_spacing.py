"""Fit all four long fingers simultaneously on the shaft with ordered fingertips."""

import sys
from itertools import combinations
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from scipy.optimize import minimize
from trc_fixture import build, surface
from trc_grasp import hand, radial
from trc_loaded_session import FRAMES, shaft
from trc_touch import finger


def ordered(values, order):
    return np.diff(values) * order


def fingers(m, side):
    skip = set(duplicates(m))
    groups = {a: [] for a in range(1, 6)}
    for g in np.flatnonzero(m.geom_contype):
        if g in skip or hand(m, g) != side:
            continue
        b = m.body(m.geom_bodyid[g]).name
        if "ph" in b or "thumb" in b:
            groups[finger(b)].append(g)
    return groups


def state(r, data, f):
    r.read(f)
    with np.load(data / f"dev01_{1 + FRAMES.index(f)}.npz", allow_pickle=False) as z:
        r.equipment.target_pose = shaft(z, f, r.equipment.mass)
        return r.forward(z["qpos"][0])


class Fit:
    def __init__(self, m, d, s):
        self.m, self.d = m, d
        bar = d.geom("bar_load")
        self.origin = bar.xpos.copy()
        self.R = bar.xmat.reshape(3, 3).copy()
        groups = fingers(m, s)
        self.gs = [g for i in range(2, 6) for g in groups[i]]
        self.pairs = [
            (a, b)
            for i, j in combinations(range(1, 6), 2)
            for a in groups[i]
            for b in groups[j]
        ]
        self.tips = np.array([m.body(f"{i}distph_{s}").id for i in range(2, 6)])
        self.ids = np.array(
            [
                [
                    m.joint(n + "_" + s).id
                    for n in (
                        f"mcp{i}_flexion",
                        f"pm{i}_flexion",
                        f"md{i}_flexion",
                        f"mcp{i}_abduction",
                    )
                ]
                for i in range(2, 6)
            ]
        )
        self.q = m.jnt_qposadr[self.ids]
        self.original = d.qpos[self.q].copy()
        self.bounds = m.jnt_range[self.ids]
        self.sign = np.sign(
            (d.xanchor[self.ids[-1, 0]] - d.xanchor[self.ids[0, 0]]) @ self.R[:, 2]
        )
        self.hit = [self.gs.index(min(groups[k], key=self.gap)) for k in range(2, 6)]
        self.free = np.delete(np.arange(len(self.gs)), self.hit)
        self.set(m.qpos0[self.q])
        self.ref = self.clearance().clip(max=0)
        self.set(self.original)
        if max(abs(self.distances()[self.hit])) > 1e-5 or self.sign == 0:
            raise ValueError("fixture")

    def gap(self, g):
        return radial(self.m, self.d, g, self.origin, self.R)

    def distances(self):
        return np.array([self.gap(g) for g in self.gs])

    def set(self, x):
        self.d.qpos[self.q] = x
        mj.mj_fwdPosition(self.m, self.d)

    def clearance(self):
        return np.array(
            [
                mj.mj_geomDistance(self.m, self.d, a, b, 0.2, None) * 1000
                for a, b in self.pairs
            ]
        )

    def separation(self):
        return ordered(
            1000 * (self.d.xpos[self.tips] - self.origin) @ self.R[:, 2], self.sign
        )

    def report(self):
        diff = self.clearance() - self.ref
        return {
            "worst_relative_mm": diff.min(),
            "worst_absolute_mm": self.clearance().min(),
            "gap_mm": min(self.distances()),
            "bad": int(sum(diff < -1e-6)),
            "tip_spacing_mm": self.separation().min(),
        }

    def solve(self):
        low, high = self.bounds.transpose(2, 0, 1)
        scale = high - low
        center = (low + high) / 2
        # Start with the axis midpoints in spread, keep the observed closure.
        seed = self.original.copy()
        seed[:, 3] = center[:, 3]

        def cost(x):
            return np.sum(((x.reshape(4, 4) - center) / scale) ** 2)

        def eq(x):
            self.set(x.reshape(4, 4))
            return self.distances()[self.hit]

        def ineq(x):
            self.set(x.reshape(4, 4))
            return np.r_[
                self.distances()[self.free],
                self.clearance() - self.ref,
                self.separation(),
            ]

        fit = minimize(
            cost,
            seed.ravel(),
            method="SLSQP",
            bounds=list(zip(low.ravel(), high.ravel())),
            constraints=[{"type": "eq", "fun": eq}, {"type": "ineq", "fun": ineq}],
            options={"maxiter": 100, "ftol": 1e-10},
        )
        residual = max(abs(eq(fit.x)).max(), -min(ineq(fit.x)))
        if not fit.success or residual > 1e-6:
            raise ValueError((fit.message, residual, self.report(), np.degrees(fit.x)))
        return fit.x.reshape(4, 4)

    def interior(self):
        # Common relative margin of every angle and every original non-hit gap.
        # Endpoints still belong to the original model. Only initial placement changes.
        lo, hi = self.bounds.transpose(2, 0, 1)
        self.set(self.original)
        free0 = self.distances()[self.free]
        if min(free0) <= 0:
            raise ValueError("multiple contacts in input")
        init = self.solve()

        def eq(x):
            self.set(x[:-1].reshape(4, 4))
            return self.distances()[self.hit]

        def ineq(x):
            q = x[:-1].reshape(4, 4)
            self.set(q)
            margin = np.minimum(q - lo, hi - q) / (hi - lo)
            return np.r_[
                margin.ravel() - x[-1],
                self.distances()[self.free] - x[-1] * free0,
                self.clearance() - self.ref,
                self.separation(),
            ]

        fit = minimize(
            lambda x: -x[-1],
            np.r_[init.ravel(), 0.0],
            method="SLSQP",
            bounds=[*zip(lo.ravel(), hi.ravel()), (0, 0.5)],
            constraints=[{"type": "eq", "fun": eq}, {"type": "ineq", "fun": ineq}],
            options={"maxiter": 180, "ftol": 1e-9},
        )
        err = max(abs(eq(fit.x)).max(), -min(ineq(fit.x)))
        if not fit.success or err > 1e-6 or fit.x[-1] <= 0:
            raise ValueError((fit.message, err, fit.x[-1]))
        print("minimum interior", fit.x[-1], np.degrees(fit.x[:-1]), flush=True)
        return fit.x[:-1].reshape(4, 4)


if __name__ == "__main__":
    folder, lib, source, directory, out = map(Path, sys.argv[1:6])
    r = build(folder, lib, source, 20)
    surface(r)
    q = state(r, directory / "private_20", FRAMES[0])
    for s in "lr":
        g = Fit(r.m, r.d, s)
        print(s, g.report(), g.hit, flush=True)
        x = g.solve()
        print(s, g.report(), np.degrees(x), flush=True)
