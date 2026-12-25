"""Audit every trunk path referencing the finite, upright donor Cylinder."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from joint_source import model, transform
from mechanics import project
from native_report import save
from paired_mechanics import FILES, digest


def scan(folder):
    file, sha = FILES["torso"]
    if digest(folder / file) != sha:
        raise ValueError(file)
    tree = ET.parse(folder / file)
    wrap = tree.find(".//Body[@name='torso']//WrapCylinder[@name='Cylinder']")
    if np.any(np.fromstring(wrap.findtext("xyz_body_rotation"), sep=" ")):
        raise ValueError("axis")
    center = np.fromstring(wrap.findtext("translation"), sep=" ")
    radius = float(wrap.findtext("radius"))
    half = float(wrap.findtext("length")) / 2
    paths = [
        a
        for a in tree.find(".//ForceSet/objects")
        if any(x.text == "Cylinder" for x in a.iter("wrap_object"))
    ]
    os.Logger.setLevelString("error")
    o = os.Model(str(folder / file))
    s = o.initSystem()
    j = o.getCoordinateSet().get("L1_T12_Flex_Ext")
    m = model(folder)
    d = mj.MjData(m)
    result = {a.get("name"): [] for a in paths}
    for x in np.linspace(-0.25, 0.25, 501):
        j.setValue(s, x, False)
        o.realizePosition(s)
        d.joint("T12_L1_FE").qpos[0] = x
        project(m, d)
        origin, R = transform(o.getBodySet().get("torso"), s)
        for n, rows in result.items():
            a = o.getMuscles().get(n)
            length = a.getLength(s)
            g = a.getGeometryPath()
            P = g.getPathPointSet()
            assert P.getSize() == 2
            X = np.array(
                [
                    R.T @ (P.get(i).getLocationInGround(s).to_numpy() - origin) - center
                    for i in [0, 1]
                ]
            )
            gap = np.maximum(
                np.linalg.norm(X[:, :2], axis=1) - radius, abs(X[:, 2]) - half
            )
            aid = m.actuator(n).id
            rows.append(
                [
                    x,
                    gap.min(),
                    g.getCurrentPath(s).getSize(),
                    length,
                    d.ten_wrapnum[m.actuator_trnid[aid, 0]],
                    d.actuator_length[aid],
                ]
            )
    for n, rows in result.items():
        x, gap, count, L, host, H = np.array(rows).T
        yield dict(
            name=n,
            samples=len(x),
            inside=int(sum(gap < 0)),
            inside_direct=int(sum((gap < 0) & (count == 2))),
            source_switch=int(sum(np.diff(count) != 0)),
            host_switch=int(sum(np.diff(host) != 0)),
            source_max_step_mm=max(abs(np.diff(L))) * 1000,
            host_max_step_mm=max(abs(np.diff(H))) * 1000,
            host_peak_rad=x[np.argmax(abs(np.diff(H))) + 1],
        )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "cylinder", list(scan(Path(sys.argv[1]))))
