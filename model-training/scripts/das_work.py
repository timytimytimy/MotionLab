"""Independent MuJoCo FK plus virtual-work check of source passive forces."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from das_source import INSERT, ORIGIN, POINTS, Source, jac, save


def compile_chain(path):
    doc = ET.parse(path)
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian")
    parent = ET.SubElement(root, "worldbody")
    for node in doc.findall(".//JointSet/objects/CustomJoint")[:9]:
        frames = node.findall("frames/PhysicalOffsetFrame")
        if (
            len(frames) != 2
            or any(float(k) for f in frames for k in f.findtext("orientation").split())
            or any(float(k) for k in frames[1].findtext("translation").split())
        ):
            raise ValueError("offset frame")
        parent = ET.SubElement(
            parent, "body", name=node.get("name"), pos=frames[0].findtext("translation")
        )
        # Kinematics only. Unit dummy inertia required for a moving MuJoCo body.
        ET.SubElement(parent, "inertial", mass="1", diaginertia="1 1 1", pos="0 0 0")
        (a,) = [
            t
            for t in node.findall(".//TransformAxis")
            if t.find("LinearFunction") is not None
        ]
        if a.findtext("LinearFunction/coefficients").split() != ["1", "0"]:
            raise ValueError("nonlinear")
        ET.SubElement(
            parent,
            "joint",
            name=a.findtext("coordinates").strip(),
            axis=a.findtext("axis"),
        )
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def verify(path):
    src = Source(path)
    m = compile_chain(path)
    if [m.joint(i).name for i in range(m.njnt)] != [k.getName() for k in src.coords]:
        raise ValueError("ordering")
    d = mj.MjData(m)
    for i, q in src.cases():
        d.qpos[:] = q
        mj.mj_forward(m, d)
        b, S, c, H, p, gap, L = src.geometry(q)

        def station(body, pt):
            k = m.body(body).id
            x = d.xpos[k] + d.xmat[k].reshape(3, 3) @ pt
            D = np.zeros((3, m.nv))
            mj.mj_jac(m, d, D, None, x, k)
            return x, D

        o, A = station("sc3", ORIGIN)
        x, B = station("ac3", INSERT)
        length = np.linalg.norm(x - o)
        stretch = length - 0.0174
        force = 40000 * (stretch + np.sqrt(stretch**2 + 1e-6))
        torque = (A - B).T @ ((x - o) * force / length)
        err = [
            abs(length - L),
            np.linalg.norm(d.body("gh3").xpos - c),
            np.linalg.norm(d.body("ac3").xpos - b),
        ]
        for idx, pt in enumerate(POINTS):
            x, D = station("ac3", pt)
            y = x - src.c
            err.append(np.linalg.norm(y - p[idx]))
            val = np.sum((y / src.r) ** 2) - 1
            F = (
                -10000
                * (val - np.sqrt(val**2 + 1e-4))
                * np.sum(src.r**2)
                * y
                / src.r**2
            )
            torque += D.T @ F
        load = src.loads(q)[0]
        fd = jac(src.offsets(q), q, 1e-5)[12:].T @ load
        delta = np.linalg.norm(fd - torque)
        if max(err) > 1e-10 or delta > 1e-5:
            raise ValueError((max(err), delta))
        yield dict(
            case=i,
            position_m=max(err),
            work_error_Nm=delta,
            length_m=length,
            ligament_N=force,
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "work", list(verify(Path(sys.argv[1]))))
