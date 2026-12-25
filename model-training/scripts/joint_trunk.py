"""Frame-origin invariant T12 comparison and explicit DiffNeuSim chain composition."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from dn_case import load
from joint_source import digest, error, host, local, model
from mechanics import project
from scipy.spatial.transform import Rotation


def trunk(folder):
    m = model(folder)
    d = mj.MjData(m)
    path = folder / "lumbar.osim"
    if (
        digest(path)
        != "2c202709deaf3c1ef85e0c528dd2933915b5c24e43311d88a40384400fb303d8"
    ):
        raise ValueError(path)
    j = ET.parse(path).find(".//CustomJoint[@name='L1_T12_IVD_jnt']")
    p, c = [
        np.fromstring(x.findtext("translation"), sep=" ")
        for x in j.iter("PhysicalOffsetFrame")
    ]
    axes = np.array(
        [np.fromstring(x.findtext("axis"), sep=" ") for x in j.iter("TransformAxis")][
            :3
        ]
    )
    names = ["T12_L1_" + k for k in ("FE", "LB", "AR")]
    np.testing.assert_allclose(axes, [m.joint(n).axis for n in names])
    offset = m.body("torso").pos + m.joint(names[0]).pos - p
    bodies = load(folder)[0]["bodies"]
    if next(b for b in bodies if b["name"] == "torso")["joint"] != "fixed":
        raise ValueError("torso")
    chain = bodies[3:9]
    if [x["joint_name"] for x in chain[3:]] != ["Abs_undo_ar", "Abs_undo_lb", "Abs_r3"]:
        raise ValueError("chain")
    worst = np.zeros(4)
    for _q in np.random.default_rng(108).uniform(
        [-0.12, -0.055, -0.02, -0.5, -0.3, -0.3],
        [0.055, 0.055, 0.02, 0.5, 0.3, 0.3],
        (256, 6),
    ):
        q = dict(zip(range(7, 10), _q[:3]))
        R = np.eye(3)
        for b in chain:
            if "coupled" in b:
                eq = b["coupled"]
                angle = np.polynomial.polynomial.polyval(
                    q[eq["master_qadr"]], eq["coef"]
                )
            else:
                angle = q[b["qadr"]]
                d.joint(b["joint_name"]).qpos[0] = angle
            R = R @ Rotation.from_rotvec(angle * np.array(b["axis"])).as_matrix()
        for n, v in zip(names, _q[3:]):
            d.joint(n).qpos[0] = v
        project(m, d)
        pos, orient = local(host(d, "sacrum"), host(d, "Abdomen"))
        pivot = pos + orient @ m.joint("Abs_r3").pos
        x, A = local(host(d, "lumbar1"), host(d, "torso"))
        S = Rotation.from_euler("ZXY", _q[3:]).as_matrix()
        worst = np.maximum(
            worst,
            error((pivot, orient), (np.array(chain[0]["pos"]), R))
            + error((x, A), (p - S @ c, S)),
        )
    return dict(
        abdominal_pivot_mm=worst[0],
        abdominal_deg=worst[1],
        backmodel_origin_mm=worst[2],
        backmodel_deg=worst[3],
        parent_pivot_difference_mm=1000 * np.linalg.norm(offset),
        neutral_difference_mm=1000 * np.linalg.norm(m.body("torso").pos - p + c),
        dn_torso="fixed",
        samples=256,
    )


if __name__ == "__main__":
    print(json.dumps(trunk(Path(sys.argv[1])), indent=2))
