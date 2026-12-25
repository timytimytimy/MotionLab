"""Restore child-frame offsets, leaving rotations, slides and muscles untouched."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import digest, fixture, project
from body_variant import lat_reference, mobilize
from passive_audit import RAJ
from spine_load import build


def restore(spec, path):
    if digest(path) != RAJ:
        raise ValueError(path)
    root = ET.parse(path)
    for s in "rl":
        joint = root.find(f".//CustomJoint[@name='walker_knee_{s}']")

        def point(body):
            return np.fromstring(
                joint.find(
                    f".//PhysicalOffsetFrame[@name='{body}_{s}_offset']"
                ).findtext("translation"),
                sep=" ",
            )

        p = point("tibia")
        np.testing.assert_allclose(
            spec.body("tibia_" + s).pos, point("femur") - p, atol=5e-7
        )
        for part in ("", "rotation2_", "rotation3_"):
            j = spec.joint("knee_angle_" + part + s)
            if np.any(j.pos):
                raise ValueError("unexpected offset")
            j.pos = p


def candidate(path):
    spec = fixture()
    mobilize(spec)
    restore(spec, path)
    m = spec.compile()
    lat_reference(m)
    return m


def relative(o, state, s):
    def transform(name):
        t = o.getBodySet().get(name + "_" + s).getTransformInGround(state)
        return np.array(
            [[t.R().get(i, j) for j in range(3)] for i in range(3)]
        ), t.p().to_numpy()

    f, x = transform("femur")
    t, y = transform("tibia")
    return f.T @ (y - x), f.T @ t


def compare(path):
    import opensim as os

    os.Logger.setLevelString("error")
    models = [build(False), candidate(path)]
    o = os.Model(str(path))
    state = o.initSystem()
    data = [mj.MjData(m) for m in models]
    for deg in range(0, 121, 5):
        for s in "rl":
            q = np.deg2rad(deg)
            n = "knee_angle_" + s
            o.getCoordinateSet().get(n).setValue(state, q)
            o.realizePosition(state)
            target, rot = relative(o, state, s)
            row = dict(side=s, deg=deg, translation_mm=[], rotation_deg=[], path_mm={})
            for m, d in zip(models, data):
                d.joint(n).qpos[0] = q
                project(m, d)
                f = d.body("femur_" + s)
                t = d.body("tibia_" + s)
                R = f.xmat.reshape(3, 3).T
                row["translation_mm"].append(
                    np.linalg.norm(R @ (t.xpos - f.xpos) - target) * 1000
                )
                row["rotation_deg"].append(
                    np.degrees(
                        np.arccos(
                            np.clip(
                                (np.trace(rot.T @ R @ t.xmat.reshape(3, 3)) - 1) / 2,
                                -1,
                                1,
                            )
                        )
                    )
                )
                for base in (
                    "bfsh",
                    "bflh",
                    "semiten",
                    "semimem",
                    "vasmed",
                    "vaslat",
                    "recfem",
                ):
                    name = base + "_" + s
                    delta = d.actuator_length[m.actuator(name).id] - o.getMuscles().get(
                        name
                    ).getLength(state)
                    row["path_mm"].setdefault(base, []).append(delta * 1000)
            yield row


if __name__ == "__main__":
    path = Path(sys.argv[1]) / "raj.osim"
    if len(sys.argv) > 2:
        from paired_mechanics import paired

        rows = paired(candidate(path), path.parent, "leg")
    else:
        rows = compare(path)
    for r in rows:
        print(json.dumps(r, allow_nan=False))
