"""One free arch coordinate. Prescribed MTP and heel, no whole-foot claims."""

import hashlib
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as osim
from foot_donor import build
from native_report import save
from scipy.optimize import brentq

LIG = "7159a867c2c49d19a9e3ed2d7df229b70bbc2ddb753a6402302ae260762bd85b"


def fascia(length):
    # D'Hondt et al., f_getPlantarFasciaStiffnessModelCasADiFunction, Natali2010.
    stretch = length / 0.146
    stress = (
        14.449 * (stretch**2 - 1 / stretch)
        + 254.02 / 20.794 * np.expm1(10.397 * (stretch**2 - 1)) * stretch**2
    )
    gate = (1 + np.tanh(4000 * (length - 0.146) - 1.1)) / 2
    return stress * 70 * stretch ** (-0.8) * gate


@contextmanager
def ligament(table):
    if hashlib.sha256(table.read_bytes()).hexdigest() != LIG:
        raise ValueError("table")
    worker = """import casadi as ca
import sys
f=ca.Function.load(sys.argv[1])
for line in sys.stdin:
    print(float(f(float(line))),flush=True)"""
    with subprocess.Popen(
        [sys.executable, "-c", worker, str(table)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH")},
    ) as proc:

        def lookup(q):
            print(float(q), file=proc.stdin, flush=True)
            return float(proc.stdout.readline())

        try:
            yield lookup
        finally:
            proc.stdin.close()


class Bench:
    def __init__(self, path, table, side, *, unilateral=False):
        self.unilateral = unilateral
        self.lig = table
        self.m = build(path, side)
        self.d = mj.MjData(self.m)
        osim.Logger.setLevelString("error")
        self.o = osim.Model(str(path))
        self.s = self.o.initSystem()
        self.a = self.o.getMuscles().get("FDB_" + side)
        self.coords = [
            self.o.getCoordinateSet().get(n + "_angle_" + side) for n in ("mtj", "mtp")
        ]

    def balance(self, q, toe, load, activation):
        m, d = self.m, self.d
        d.qpos[:] = [q, np.deg2rad(toe)]
        mj.mj_forward(m, d)
        p = (d.geom("s3").xpos + d.geom("s4").xpos) / 2
        ext = np.zeros(2)
        mj.mj_applyFT(
            m, d, np.array([0.0, load, 0.0]), np.zeros(3), p, m.body("forefoot").id, ext
        )
        f = 0.0
        if activation is not None:
            for c, x in zip(self.coords, d.qpos, strict=True):
                c.setValue(self.s, float(x), False)
            self.a.setActivation(self.s, activation)
            self.o.realizeVelocity(self.s)
            self.a.computeEquilibrium(self.s)
            self.o.realizeDynamics(self.s)
            f = self.a.getTendonForce(self.s)
        pf = fascia(d.ten_length[1])
        if self.unilateral and d.ten_length[1] <= 0.146:
            pf = 0.0
        lig = float(self.lig(q))
        net = (
            ext
            - d.qfrc_bias
            - d.ten_J.reshape(2, 2).T @ np.array([f, pf])
            + np.array([lig, 0])
        )
        return net[0], {
            "angle_deg": np.rad2deg(q),
            "pad_y_mm": p[1] * 1000,
            "pf_N": pf,
            "fdb_N": f,
            "lig_Nm": lig,
            "toe_fixture_Nm": -net[1],
            "residual_Nm": net[0],
        }

    def solve(self, toe, load, activation):
        def fn(q):
            return self.balance(q, toe, load, activation)[0]

        lo, hi = np.deg2rad([-10, 10])
        if fn(lo) <= 0 or fn(hi) >= 0:
            return None
        q = brentq(fn, lo, hi, xtol=1e-11)
        slope = (fn(q + 1e-6) - fn(q - 1e-6)) / 2e-6
        error, row = self.balance(q, toe, load, activation)
        if abs(error) > 1e-6 or not slope < 0:
            raise ValueError("equilibrium")
        return row | {"stiffness_Nm_rad": -slope}


def audit(path, table):
    with ligament(table) as lookup:
        for unilateral in (False, True):
            yield from grid(path, lookup, unilateral)


def grid(path, table, unilateral):
    for side in "rl":
        b = Bench(path, table, side, unilateral=unilateral)
        for toe in (0, 15, 30):
            for level in (None, 0.01, 0.25):
                for load in (0, 100, 200, 300, 400):
                    result = b.solve(toe, load, level)
                    yield {
                        "rule": "tension" if unilateral else "source",
                        "side": side,
                        "toe_deg": toe,
                        "activation": "removed" if level is None else level,
                        "load_N": load,
                        "status": "solved" if result else "unbracketed",
                        **(result or {}),
                    }


if __name__ == "__main__":
    save(Path(sys.argv[3]), "load", list(audit(Path(sys.argv[1]), Path(sys.argv[2]))))
