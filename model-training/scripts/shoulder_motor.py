"""Drive actual OpenSim Millard copies with measured host tendon lengths."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_rollout import Body, arms
from body_variant import AC, GH, SC
from chain_audit import cables
from drive_scan import isolated
from exact_joints import Exact


class Bank:
    def __init__(self, folder, names):
        os.Logger.setLevelString("error")
        self.donor = o = os.Model(str(folder / "shoulder.osim"))
        self.orig = o.initSystem()
        self.names = names
        self.model = m = os.Model()
        self.parts = []
        self.owned = []
        for i, k in enumerate(names):
            src = os.Millard2012EquilibriumMuscle.safeDownCast(o.getMuscles().get(k))
            raw = src.clone()
            self.owned.append(raw)
            a = os.Millard2012EquilibriumMuscle.safeDownCast(raw)
            g = a.updGeometryPath()
            g.updWrapSet().clearAndDestroy()
            g.updPathPointSet().clearAndDestroy()
            b = os.Body("end" + str(i), 1.0, os.Vec3(0), os.Inertia(1))
            j = os.SliderJoint("axis" + str(i), m.getGround(), b)
            m.addBody(b)
            m.addJoint(j)
            a.addNewPathPoint("origin", m.getGround(), os.Vec3(0))
            a.addNewPathPoint("end", b, os.Vec3(0))
            m.addForce(a)
            raw.thisown = False
            self.parts.append((src, a, j))
        self.state = m.initSystem()

    def forces(self, length, level):
        s = self.state
        for idx, ((_, a, j), x) in enumerate(zip(self.parts, length, strict=True)):
            j.updCoordinate().setValue(s, float(x), False)
            # Static inversion can follow a rollout on the same slider model.
            j.updCoordinate().setSpeedValue(s, 0.0)
            a.setActivation(
                s, float(level) if np.isscalar(level) else float(level[idx])
            )
        self.model.equilibrateMuscles(s)
        self.model.realizeDynamics(s)
        np.testing.assert_allclose(
            [a.getLength(s) for _, a, _ in self.parts], length, atol=1e-10
        )
        values = np.array(
            [
                [a.getTendonForce(s), a.getNormalizedFiberLength(s)]
                for _, a, _ in self.parts
            ]
        )
        if not np.isfinite(values).all():
            raise ValueError("nonfinite")
        return values

    def verify(self):
        o = self.donor
        s = self.orig
        length = [a.getLength(s) for a, _, _ in self.parts]
        peak = 0
        for level in (0.1, 0.5, 0.9):
            for a, _, _ in self.parts:
                a.setActivation(s, level)
            o.equilibrateMuscles(s)
            o.realizeDynamics(s)
            assumed = self.forces(length, level)
            target = np.array([a.getTendonForce(s) for a, _, _ in self.parts])
            peak = max(peak, max(abs(target - assumed[:, 0])))
        return peak


def assess(folder, lib, register=None):
    ref = Body(folder, lib, True)
    forces = {}
    ex = Exact(
        folder,
        free_shoulders=True,
        probe_hook=lambda spec: forces.update(cables(spec, folder)),
    )
    m = ex.m
    d = mj.MjData(m)
    if register is not None:
        register(ex, d, forces)
    bank = Bank(folder, [n[6:-2] for n in forces if n.endswith("_r")])
    err = bank.verify()
    if err > 1e-4:
        raise ValueError(err)
    details = []
    data = []
    for f in (0.0, 0.1, 0.5, 0.9):
        q = ref.initial.copy()
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                lo, hi = ref.ranges[ex.names.index(n)]
                q[n] = f * (hi if lo == 0 else lo)
        B = ex.forward(d, q)
        ref.routes.apply(m, d)
        R = arms(m, d, B)[ref.ids]
        L = d.actuator_length[ref.ids].copy()
        low, high = [ref.equilibrate(L, x)[1] for x in (0.0, 1.0)]
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        for side in "rl":
            ids = [m.tendon("probe_" + n + "_" + side).id for n in bank.names]
            lengths = d.ten_length[ids].copy()
            rest, full = [bank.forces(lengths, x) for x in (0.01, 1.0)]
            delta = full[:, 0] - rest[:, 0]
            axes = [k + "_" + side for k in SC + AC + GH]
            cols = [ex.names.index(n) for n in axes]
            G = -J[ids] @ B[:, cols]
            for i, n in enumerate(bank.names):
                details.append(
                    dict(
                        side=side,
                        frac=f,
                        muscle=n,
                        L_m=lengths[i],
                        rest_N=rest[i, 0],
                        full_N=full[i, 0],
                        norm_fiber=full[i, 1],
                        SC3_arm_mm=G[i, 1] * 1000,
                        SC3_gain_Nm=G[i, 1] * delta[i],
                        verify_N=err,
                    )
                )
            A = R[:, cols].T * (high - low)
            extra = G.T * delta
            C = np.column_stack([A, extra])
            bias = (
                (B.T @ (d.qfrc_passive - d.qfrc_bias))[cols]
                + R[:, cols].T @ low
                + G.T @ rest[:, 0]
            )
            from scipy.optimize import lsq_linear

            fit = lsq_linear(C, -bias, method="bvls", bounds=(0.0, 1.0))
            if not fit.success:
                raise ValueError("fit")
            for i, name in enumerate(axes[:5]):
                neg, pos = isolated(A, i)
                newneg, newpos = isolated(C, i)
                data.append(
                    dict(
                        axis=name,
                        frac=f,
                        neg=neg,
                        pos=pos,
                        added_neg=newneg,
                        added_pos=newpos,
                        passive_bias_Nm=bias[i],
                        residual_Nm=fit.fun[i],
                        joint8_error_Nm=np.linalg.norm(fit.fun),
                    )
                )
    return data, details


if __name__ == "__main__":
    for rows, name in zip(
        assess(Path(sys.argv[1]), sys.argv[2]), ["balance", "muscles"]
    ):
        with (Path(sys.argv[3]) / (name + ".csv")).open("w") as out:
            w = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            for r in rows:
                w.writerow(
                    {
                        k: format(v, ".9g") if isinstance(v, float) else v
                        for k, v in r.items()
                    }
                )
