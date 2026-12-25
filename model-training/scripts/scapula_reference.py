"""Independent donor AC closure, virtual work and bounded equilibrium. No hand loads."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import opensim as os
from joint_source import digest, transform
from native_report import save
from scipy.linalg import null_space
from scipy.optimize import lsq_linear


class Girdle:
    def __init__(self, folder):
        file = folder / "shoulder.osim"
        if (
            digest(file)
            != "9342ecc5534a533e78ac2efcc72ab6377a5220a71bda1c25f5675ba51e9d8e16"
        ):
            raise ValueError(file)
        ac = ET.parse(file).find(".//PointConstraint[@name='AC']")
        self.points = [
            np.fromstring(ac.findtext("location_body_" + str(i)), sep=" ")
            for i in [1, 2]
        ]
        os.Logger.setLevelString("error")
        o = self.o = os.Model(str(file))
        self.s = o.initSystem()
        o.assemble(self.s)
        self.body = list(o.getBodySet())
        self.ms = list(o.getMuscles())
        self.labels = [a.getName() for a in self.ms]
        self.extra = np.array(
            [
                k.startswith(
                    ("Trapezius", "SerratusAnterior", "Rhomboideus", "PectoralisMinor")
                )
                for k in self.labels
            ]
        )
        if sum(self.extra) != 10:
            raise ValueError("donor paths")
        self.axes = [
            o.getCoordinateSet().get(n)
            for n in (
                "clav_prot",
                "clav_elev",
                "scapula_abduction",
                "scapula_elevation",
                "scapula_upward_rot",
                "scapula_winging",
                "plane_elv",
                "shoulder_elv",
                "axial_rot",
            )
        ]
        self.base = self.q()

    def q(self):
        return np.array([a.getValue(self.s) for a in self.axes])

    def put(self, q):
        for a, x in zip(self.axes, q, strict=True):
            a.setValue(self.s, float(x), False)
        self.o.realizePosition(self.s)

    def ac(self):
        points = []
        for k, p in zip(("clavicle", "scapula"), self.points):
            x, R = transform(self.o.getBodySet().get(k), self.s)
            points.append(x + R @ p)
        return points[0] - points[1]

    def pose(self, delta):
        self.put(self.base + delta)
        self.o.assemble(self.s)
        self.o.realizePosition(self.s)
        if np.linalg.norm(self.ac()) > 1e-6:
            raise ValueError(self.ac())
        return self.q()

    def sample(self, q):
        self.put(q)
        g = self.o.getGravity().to_numpy()
        energy = -sum(
            b.getMass()
            * (b.findStationLocationInGround(self.s, b.getMassCenter()).to_numpy() @ g)
            for b in self.body
        )
        return np.r_[self.ac(), energy, [a.getLength(self.s) for a in self.ms]]

    def derivative(self, q, h):
        jac = np.column_stack(
            [
                (self.sample(q + x) - self.sample(q - x)) / (2 * h)
                for x in h * np.eye(len(q))
            ]
        )
        self.put(q)
        return jac

    def forces(self, activation):
        for a, x in zip(self.ms, activation, strict=True):
            a.setActivation(self.s, float(x))
        self.o.equilibrateMuscles(self.s)
        self.o.realizeDynamics(self.s)
        return np.array([a.getTendonForce(self.s) for a in self.ms])

    def solve(self, case, delta):
        q = self.pose(delta)
        gap = np.linalg.norm(self.ac())
        J = self.derivative(q, 1e-5)
        fine = self.derivative(q, 5e-6)
        N = null_space(J[:3], rcond=1e-7)
        if N.shape != (9, 6):
            raise ValueError(N.shape)
        start = np.full(len(self.ms), 0.01)
        low = self.forces(start)
        high = self.forces(np.ones_like(low))
        for mode in ["free", "removed", "fixed_low", "closed"]:
            basis = np.eye(9) if mode == "free" else N
            keep = ~self.extra if mode == "removed" else np.ones(len(low), bool)
            active = keep & (~self.extra if mode == "fixed_low" else True)
            bias = J[3] + low[keep] @ J[4:][keep]
            matrix = J[4:][active].T * (high - low)[active]
            fit = lsq_linear(
                basis.T @ matrix, -basis.T @ bias, method="bvls", bounds=(0, 1)
            )
            if not fit.success:
                raise RuntimeError(case)
            wanted = low.copy()
            wanted[active] += (high - low)[active] * fit.x
            left = start.copy()
            right = np.ones_like(left)
            for _ in range(18):
                mid = (left + right) * 0.5
                values = self.forces(mid)
                mask = values < wanted
                left[mask] = mid[mask]
                right[~mask] = mid[~mask]
            actual = self.forces(np.where(active, (left + right) * 0.5, start))
            mismatch = J[3] + actual[keep] @ J[4:][keep]
            reaction = (
                np.linalg.lstsq(J[:3].T, -mismatch, rcond=None)[0]
                if mode != "free"
                else np.zeros(3)
            )
            yield dict(
                case=case,
                mode=mode,
                gap_mm=1000 * gap,
                rank=9 - N.shape[1],
                closure_work=max(abs(J[:3] @ N).flatten()),
                fd_arm_mm=1000 * abs(J[4:] - fine[4:]).max(),
                fit_Nm=np.linalg.norm(fit.fun),
                actual_Nm=np.linalg.norm(mismatch + J[:3].T @ reaction),
                AC_N=np.linalg.norm(reaction),
                max_force_error_N=max(abs(actual[keep] - wanted[keep])),
                **{a.getName(): x for a, x in zip(self.axes, q)},
            )


def scan(folder):
    g = Girdle(folder)
    for i, changes in enumerate(
        [
            {},
            {2: 0.12},
            {2: -0.12},
            {3: 0.1},
            {3: -0.1},
            {4: 0.2},
            {4: -0.1},
            {5: 0.12},
            {5: -0.12},
            {4: 0.25, 7: 0.6},
            {2: -0.12, 4: 0.25, 7: 1.0},
            {3: 0.08, 4: 0.4, 7: 1.2},
        ]
    ):
        delta = np.zeros(9)
        for k, x in changes.items():
            delta[k] = x
        yield from g.solve(i, delta)


if __name__ == "__main__":
    save(Path(sys.argv[2]), "closure", list(scan(Path(sys.argv[1]))))
