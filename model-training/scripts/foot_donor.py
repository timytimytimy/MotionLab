"""Isolated four-body donor, fixed calcaneus, no implicit native muscle forces."""

import hashlib
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as osim
from native_report import save

SHA = "fea9ebbb54bc209ff464f8c6b3af16d5fa24952e47ea3a834f630a0d6958f570"


def vec(s):
    return np.fromstring(s, sep=" ")


def fmt(v):
    return " ".join(map(str, v))


def build(path, side):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA or side not in ("r", "l"):
        raise ValueError("donor")
    root = ET.fromstring(raw)

    def get(tag, name):
        return root.find(f'.//{tag}[@name="{name}_{side}"]')

    xml = ET.Element("mujoco")
    ET.SubElement(xml, "compiler", angle="radian", autolimits="true")
    ET.SubElement(xml, "option", gravity="0 -9.81 0")
    parent = ET.SubElement(xml, "worldbody")
    bodies = {}
    for name, joint in zip(
        ("calcn", "midfoot", "forefoot", "toes"),
        (None, "midtarsal", "tarsometatarsal", "mtp"),
        strict=True,
    ):
        src = get("Body", name)
        pos = "0 0 0"
        if joint:
            j = get("WeldJoint" if name == "forefoot" else "CustomJoint", joint)
            p, c = j.findall(".//PhysicalOffsetFrame")
            np.testing.assert_array_equal(vec(c.findtext("translation")), 0)
            for x in (p, c):
                np.testing.assert_array_equal(vec(x.findtext("orientation")), 0)
            pos = p.findtext("translation")
        body = ET.SubElement(parent, "body", name=name, pos=pos)
        bodies[name] = body
        if joint and name != "forefoot":
            axis = j.find(".//TransformAxis")
            if axis.findtext(".//coefficients").strip() != "1 0":
                raise ValueError("nonlinear")
            ET.SubElement(
                body,
                "joint",
                name="mtj" if name == "midfoot" else "mtp",
                axis=axis.findtext("axis"),
                range=j.findtext(".//Coordinate/range"),
            )
        ET.SubElement(
            body,
            "inertial",
            mass=src.findtext("mass"),
            pos=src.findtext("mass_center"),
            diaginertia=fmt(vec(src.findtext("inertia"))[:3]),
        )
        parent = body
    for i in range(1, 6):
        g = get("ContactSphere", f"s{i}")
        ET.SubElement(
            bodies[g.findtext("socket_frame").split("/")[-1][:-2]],
            "geom",
            type="sphere",
            name=f"s{i}",
            size=g.findtext("radius"),
            pos=g.findtext("location"),
            contype="0",
            conaffinity="0",
        )
    obj = get("WrapCylinder", "MetatarsalHead")
    pos = vec(obj.findtext("translation"))
    r = float(obj.findtext("radius"))
    ET.SubElement(
        bodies["forefoot"],
        "geom",
        name="head",
        type="cylinder",
        pos=fmt(pos),
        size=fmt([r, float(obj.findtext("length")) / 2]),
        contype="0",
        conaffinity="0",
    )
    ET.SubElement(
        bodies["forefoot"], "site", name="plantar", pos=fmt(pos - [0, 2 * r, 0])
    )
    tendon = ET.SubElement(xml, "tendon")
    for tag, name in (("Thelen2003Muscle", "FDB"), ("Ligament", "PlantarFascia")):
        route = ET.SubElement(tendon, "spatial", name=name)
        for i, p in enumerate(get(tag, name).findall(".//PathPoint")):
            key = name + str(i)
            ET.SubElement(
                bodies[p.findtext("socket_parent_frame").split("/")[-1][:-2]],
                "site",
                name=key,
                pos=p.findtext("location"),
            )
            if i:
                ET.SubElement(route, "geom", geom="head", sidesite="plantar")
            ET.SubElement(route, "site", site=key)
    return mj.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))


def audit(path, side):
    osim.Logger.setLevelString("error")
    o = osim.Model(str(path))
    s = o.initSystem()
    m = build(path, side)
    d = mj.MjData(m)
    coords = [o.getCoordinateSet().get(n + "_angle_" + side) for n in ("mtj", "mtp")]
    f = o.getMuscles().get("FDB_" + side)
    pf = osim.Ligament.safeDownCast(o.getForceSet().get("PlantarFascia_" + side))

    def lengths(q):
        for c, x in zip(coords, q, strict=True):
            c.setValue(s, float(x), False)
        o.realizePosition(s)
        d.qpos[:] = q
        mj.mj_forward(m, d)
        return np.array([f.getLength(s), pf.getLength(s), *d.ten_length])

    for arch in (-10, -5, 0, 5, 10):
        for toe in (-15, 0, 15, 30, 45):
            q = np.radians([arch, toe])
            eps = 1e-6
            fd = np.array(
                [(lengths(q - v) - lengths(q + v)) / (2 * eps) for v in eps * np.eye(2)]
            )
            L = lengths(q)
            arm = np.array(
                [[a.computeMomentArm(s, c) for a in (f, pf)] for c in coords]
            )
            jac = -d.ten_J.reshape(2, 2).T
            yield {
                "side": side,
                "arch_deg": arch,
                "toe_deg": toe,
                "os_mm": 1000 * L[0],
                "mj_mm": 1000 * L[2],
                "max_dL_mm": 1000 * abs(L[:2] - L[2:]).max(),
                "os_mtj_mm": 1000 * arm[0, 0],
                "os_mtp_mm": 1000 * arm[1, 0],
                "arm_error_mm": 1000 * abs(arm - jac).max(),
                "os_fd_mm": 1000 * abs(arm - fd[:, :2]).max(),
                "mj_fd_mm": 1000 * abs(jac - fd[:, 2:]).max(),
                "paired_mm": 1000 * max(abs(L[0] - L[1]), abs(L[2] - L[3])),
            }


if __name__ == "__main__":
    save(
        Path(sys.argv[2]),
        "foot",
        [row for side in "rl" for row in audit(Path(sys.argv[1]), side)],
    )
