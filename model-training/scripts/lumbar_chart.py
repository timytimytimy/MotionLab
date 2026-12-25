"""Reconstruct joint-coordinate semantics and child pivots, retaining independent T12."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from dn_case import digest, load
from mechanics import TRUNK, project
from scipy.spatial.transform import Rotation
from trunk_frames import variant

CH = "b658abacb71b114704e16ad63288ee78c21eca3db8fcbdf863606e3529ae00c9"


def chart(folder):
    f = folder / "ch9.osim"
    if digest(f) != CH:
        raise ValueError(f)
    root = ET.parse(f)

    def slope(x):
        a, b = np.fromstring(x.findtext(".//coefficients"), sep=" ")
        if b:
            raise ValueError("not linear")
        return a

    joints = list(root.iter("CustomJoint"))
    factors = {
        x.findtext("coordinates").strip(): slope(x)
        for x in joints[0].iter("TransformAxis")
        if x.findtext("coordinates").strip()
    }
    motion = {
        x.findtext("dependent_coordinate_name").strip(): (
            x.findtext("independent_coordinate_names").strip(),
            slope(x),
        )
        for x in root.iter("CoordinateCouplerConstraint")
    }
    pivots = [
        (
            np.fromstring(j.findtext("location_in_parent"), sep=" "),
            np.fromstring(j.findtext("location"), sep=" "),
        )
        for j in joints
    ]
    if len(motion) != 12 or len(pivots) != 5:
        raise ValueError("spine")
    return factors, motion, pivots


def restore_chart(m, folder, pivot=True, abdomen=True):
    factors, motion, pivots = chart(folder)
    for name, (master, coeff) in motion.items():
        (i,) = np.flatnonzero(m.eq_obj1id == m.joint(name).id)
        if m.eq_obj2id[i] != m.joint(master).id:
            raise ValueError(name)
        m.eq_data[i, 1] = coeff / factors[master]
    if abdomen:
        # DN cancels axial and lateral L5, but inherits its flexion. Our parent is sacrum.
        model, _ = load(folder)
        a = next(x for x in model["bodies"] if x["joint_name"] == "Abs_r3")
        (i,) = np.flatnonzero(m.eq_obj1id == m.joint("Abs_r3").id)
        if m.body("Abdomen").parentid[0] != m.body("sacrum").id:
            raise ValueError("requires pivot")
        m.eq_data[i, 1] = 1 + a["coupled"]["coef"][1]
    if pivot:
        for i, (p, c) in enumerate(pivots):
            b = m.body("lumbar" + str(5 - i))
            np.testing.assert_allclose(b.pos, p - c, atol=1e-8)
            m.jnt_pos[b.jntadr[0] : b.jntadr[0] + 3] = c
    return factors


def reference(folder, *, accuracy=None):
    chart(folder)
    os.Logger.setLevelString("error")
    model = os.Model(str(folder / "ch9.osim"))
    if accuracy is not None:
        model.set_assembly_accuracy(accuracy)
    s = model.initSystem()

    def sample(q):
        for name, value in zip(TRUNK, q):
            x = model.getCoordinateSet().get(name)
            if not x.getRangeMin() <= value <= x.getRangeMax():
                raise ValueError(name)
            x.setValue(s, float(value), False)
        model.assemble(s)
        model.realizePosition(s)

        def pose(n):
            t = model.getBodySet().get(n).getTransformInGround(s)
            return t.T().to_numpy(), np.array(
                [[t.R().get(i, j) for j in range(3)] for i in range(3)]
            )

        x, R = pose("sacrum")
        return [
            (R.T @ (y - x), R.T @ S)
            for y, S in (pose("lumbar" + str(i)) for i in range(5, 0, -1))
        ]

    return sample


def grid():
    for k in range(3):
        for a in np.linspace(-0.2, 0.2, 21):
            yield np.eye(3)[k] * a
    yield from np.random.default_rng(907).uniform(
        [-0.4, -0.14, -0.12], [0.2, 0.14, 0.12], (100, 3)
    )


def run(folder):
    oracle = reference(folder)
    samples = [(q, oracle(q)) for q in grid()]
    m = variant(folder)
    for mode in ("host", "chart", "pivots"):
        factors = (
            {n: 1 for n in TRUNK[:3]}
            if mode == "host"
            else restore_chart(m, folder, mode == "pivots")
        )
        d = mj.MjData(m)
        for q, ref in samples:
            for n, x in zip(TRUNK, q):
                d.joint(n).qpos[0] = x * factors[n]
            project(m, d)
            sac = d.body("sacrum")
            T = sac.xmat.reshape(3, 3).T
            errors = []
            for j, (p, R) in enumerate(ref):
                b = d.body("lumbar" + str(5 - j))
                S = T @ b.xmat.reshape(3, 3)
                errors.append(
                    [
                        np.linalg.norm(T @ (b.xpos - sac.xpos) - p) * 1000,
                        np.rad2deg(Rotation.from_matrix(R.T @ S).magnitude()),
                    ]
                )
            yield dict(mode=mode, q=q.tolist(), errors=errors)


if __name__ == "__main__":
    for x in run(Path(sys.argv[1])):
        print(json.dumps(x))
