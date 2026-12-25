"""Trace all 416 ranges through the source XML, compilation and assembly."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from abdomen import SHA
from body_cpu import digest, fixture, project
from spine_load import build

RAJ = "3f5c5f23e486073f2ad2aa4a4967ffe2fcdd582b1e355512bc54f70c36376bf4"


def decode(span, r):
    a, b = span
    u, v = r
    if not (b > a and v > u > 0):
        raise ValueError("invalid range")
    fiber = (b - a) / (v - u)
    return fiber, (a * v - b * u) / (v - u)


def sources(folder):
    result = {}
    for group, file in [("torso", "myotorso"), ("leg", "myolegs"), ("arm", "myoarm_r")]:
        path = folder / group / "assets" / (file + "_muscle.xml")
        for node in ET.parse(path).iter():
            if "lengthrange" not in node.attrib:
                continue
            span = np.fromstring(node.get("lengthrange"), sep=" ")
            if node.tag == "muscle":
                if node.get("range") or node.get("class") != "myoarm_forearm_muscle":
                    raise ValueError(node.attrib)
                r = np.array([0.75, 1.05])
            else:
                r = np.fromstring(node.get("biasprm"), sep=" ")[:2]
            result[node.get("name")] = (group, span, r, node.tag)
    return result


def audit(folder):
    source = sources(folder)
    base = fixture().compile()
    m = build(False)
    d = mj.MjData(m)
    project(m, d)
    for i in range(m.nu):
        a = m.actuator(i)
        name = a.name
        b = base.actuator(name)
        group, span, r, tag = source[name.removesuffix("_left")]
        f, t = decode(a.lengthrange, a.biasprm[:2])
        inputs = np.r_[a.lengthrange, a.biasprm[:2]]
        yield dict(
            active_offset=decode(a.lengthrange, a.gainprm[:2])[1],
            active_range=a.gainprm[:2].tolist(),
            name=name,
            group=group,
            tag=tag,
            source_equal=bool(np.array_equal(inputs, np.r_[span, r])),
            base_equal=bool(
                np.array_equal(inputs, np.r_[b.lengthrange, b.biasprm[:2]])
            ),
            source_offset=decode(span, r)[1],
            span_range=inputs.tolist(),
            fiber=f,
            offset=t,
            length=d.actuator_length[i],
            norm=(d.actuator_length[i] - t) / f,
            fmax=a.biasprm[2],
            passive_N=-d.actuator_force[i],
        )


def compare(path, leg):
    import opensim as os

    if digest(path) != (RAJ if leg else SHA):
        raise ValueError(path)
    os.Logger.setLevelString("error")
    o = os.Model(str(path))
    state = o.initSystem()
    muscles = o.getMuscles()
    m = build(False)
    d = mj.MjData(m)
    names = [
        m.actuator(i).name for i in range(m.nu) if muscles.contains(m.actuator(i).name)
    ]
    for deg in range(0, 91, 5) if leg else range(-9, 10):
        for side in "rl" if leg else [""]:
            j = "hip_flexion_" + side if leg else "T12_L1_FE"
            c = o.getCoordinateSet().get(j if leg else "L1_T12_Flex_Ext")
            angle = np.deg2rad(deg)
            c.setValue(state, angle)
            d.joint(j).qpos[0] = angle
        for n in names:
            muscles.get(n).setActivation(state, 0)
        o.equilibrateMuscles(state)
        o.realizeDynamics(state)
        project(m, d)
        for n in names:
            a = muscles.get(n)
            i = m.actuator(n).id
            yield [
                n,
                deg,
                a.getLength(state),
                a.getTendonSlackLength(),
                a.getOptimalFiberLength(),
                a.getPassiveFiberForce(state) / a.getMaxIsometricForce(),
                d.actuator_length[i],
                -d.actuator_force[i] / m.actuator_gainprm[i, 2],
                a.getActivation(state),
            ]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = (
        audit(folder) if len(sys.argv) == 2 else compare(folder, sys.argv[2] == "leg")
    )
    for row in rows:
        print(json.dumps(row, allow_nan=False))
