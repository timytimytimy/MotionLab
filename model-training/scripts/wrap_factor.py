"""Factorial replay of IL_L2 coordinates in the common torso frame, no model edits."""

import csv
import itertools
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from joint_source import host, model, transform
from mechanics import project
from paired_mechanics import FILES, digest
from path_inventory import topology


def factors(folder):
    file, sha = FILES["torso"]
    if digest(folder / file) != sha:
        raise ValueError(file)
    tree = ET.parse(folder / file)
    wrap = tree.find(".//Body[@name='torso']//WrapCylinder[@name='Cylinder']")
    if np.any(np.fromstring(wrap.findtext("xyz_body_rotation"), sep=" ")):
        raise ValueError("orientation")
    os.Logger.setLevelString("error")
    o = os.Model(str(folder / file))
    s = o.initSystem()
    j = o.getCoordinateSet().get("L1_T12_Flex_Ext")
    m = model(folder)
    d = mj.MjData(m)
    for side in "rl":
        name = "IL_L2_" + side
        pts, ws = topology(m, m.actuator(name).id)
        g = m.geom(ws[0][1])
        np.testing.assert_allclose(g.quat, [1, 0, 0, 0])
        native = tree.find(f".//Thelen2003Muscle[@name='{name}']")
        src = list(native.iter("PathPoint"))
        if [x.findtext("socket_parent_frame").split("/")[-1] for x in src] != [
            "pelvis",
            "lumbar2",
        ]:
            raise ValueError(name)
        p = [
            np.array([x[2] for x in pts]),
            np.array([np.fromstring(x.findtext("location"), sep=" ") for x in src]),
        ]
        center = [g.pos.copy(), np.fromstring(wrap.findtext("translation"), sep=" ")]
        radius = [g.size[0], float(wrap.findtext("radius"))]
        angles = np.linspace(0.07, 0.1, 301)
        path = np.empty((2, 2, len(angles), 2, 3))
        donor = o.getMuscles().get(name)
        point_counts = []
        for i, x in enumerate(angles):
            j.setValue(s, x, False)
            o.realizePosition(s)
            donor.getLength(s)
            point_counts.append(donor.getGeometryPath().getCurrentPath(s).getSize())
            d.joint("T12_L1_FE").qpos[0] = x
            project(m, d)
            for kin in (0, 1):

                def frame(n):
                    if kin:
                        return transform(o.getBodySet().get(n), s)
                    return host(d, "sacrum" if n == "pelvis" else n)

                origin, R = frame("torso")
                for k, n in enumerate(["pelvis", "lumbar2"]):
                    base, Q = frame(n)
                    for a in range(2):
                        path[kin, a, i, k] = R.T @ (base + Q @ p[a][k] - origin)
        for kin, a, c, r in itertools.product(range(2), repeat=4):
            X = path[kin, a] - center[c]
            A = X[:, 0, :2]
            V = X[:, 1, :2] - A
            f = np.clip(-np.sum(A * V, axis=1) / np.sum(V * V, axis=1), 0, 1)
            line = np.linalg.norm(A + f[:, None] * V, axis=1) - radius[r]
            gap = np.linalg.norm(X[:, :, :2], axis=2) - radius[r]
            bad = gap.min(axis=1) < 0
            yield dict(
                side=side,
                source_frames=kin,
                source_sites=a,
                source_center=c,
                source_radius=r,
                inside=int(sum(bad)),
                donor_straight=point_counts.count(2)
                if kin == a == c == r == 1
                else None,
                crossings=int(sum(np.diff(bad))),
                blocked=int(sum((line < 0) & ~bad)),
                gap_at_switch_mm=1000 * gap[155, 0],
                min_gap_mm=1000 * gap.min(),
                min_line_mm=1000 * line.min(),
                axial_max_mm=1000 * max(abs(X[:, :, 2].flatten())),
            )


if __name__ == "__main__":
    data = list(factors(Path(sys.argv[1])))
    w = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
