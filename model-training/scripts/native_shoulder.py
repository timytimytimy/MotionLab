"""Forward coupling of 20 or 22 Millard muscles. No limit or friction changes."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_contact import native
from scipy.optimize import lsq_linear
from shoulder_motor import AC, GH, SC, Bank, cables


class Extra:
    def __init__(self, folder):
        self.folder = folder
        self.forces = {}
        self.banks = []

    def add(self, spec):
        self.forces.update(cables(spec, self.folder))

    def matrix(self, m, d):
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        return -J[self.ids]

    def prepare(self, m, d, P, ex):
        self.ids = [m.tendon(n).id for n in self.forces]
        axes = [6 + ex.names.index(k + "_" + s) for s in "rl" for k in SC + AC + GH]
        self.axes = axes
        self.codes = []
        arms = self.matrix(m, d) @ P
        L = d.ten_length[self.ids]
        base = P.T @ (d.qfrc_bias - d.qfrc_passive - d.qfrc_applied)
        for side in "rl":
            ix = np.array(
                [i for i, n in enumerate(self.forces) if n.endswith("_" + side)]
            )
            names = [list(self.forces)[i][6:-2] for i in ix]
            bank = Bank(self.folder, names)
            if bank.verify() > 1e-4:
                raise ValueError("donor verification")
            lengths = L[ix]
            low, high = [bank.forces(lengths, a)[:, 0] for a in (0.01, 1.0)]
            A = arms[ix][:, axes].T
            fit = lsq_linear(
                A * (high - low), base[axes] - A @ low, method="bvls", bounds=(0, 1)
            )
            if not fit.success:
                raise RuntimeError("init")
            # Invert measured equilibrium forces, then hold excitation fixed for the trial.
            target = low + fit.x * (high - low)
            a, b = np.full(10, 0.01), np.ones(10)
            for _ in range(18):
                mid = (a + b) / 2
                force = bank.forces(lengths, mid)[:, 0]
                a = np.where(force < target, mid, a)
                b = np.where(force < target, b, mid)
            bank.forces(lengths, (a + b) / 2)
            self.codes.extend(((a + b) / 2).tolist())
            self.banks.append((ix, bank))

    def step(self, m, d, h):
        R = self.matrix(m, d)
        v = -R @ d.qvel
        lengths = d.ten_length[self.ids]
        force = np.zeros(len(self.ids))
        for ix, bank in self.banks:
            s = bank.state
            for i, (_, a, j) in zip(ix, bank.parts):
                j.updCoordinate().setValue(s, float(lengths[i]), False)
                j.updCoordinate().setSpeedValue(s, float(v[i]))
            bank.model.realizeDynamics(s)
            updates = []
            for i, (_, a, j) in zip(ix, bank.parts):
                force[i] = a.getTendonForce(s)
                if not a.getIgnoreTendonCompliance(s):
                    updates.append((a, a.getFiberLength(s) + h * a.getFiberVelocity(s)))
            for a, length in updates:
                if length < a.getMinimumFiberLength():
                    raise ValueError("fiber limit")
                a.setFiberLength(s, length)
        if not np.isfinite(force).all():
            raise ValueError("force")
        if hasattr(self, "force_observer"):
            self.force_observer(self, force, R)
        return R.T @ force


if __name__ == "__main__":
    for ms in (1, 0.5, 0.25):
        print(
            json.dumps(
                native(
                    Path(sys.argv[1]),
                    sys.argv[2],
                    ms,
                    "elliptic",
                    extra=Extra(Path(sys.argv[1])),
                ),
                allow_nan=False,
            ),
            flush=True,
        )
