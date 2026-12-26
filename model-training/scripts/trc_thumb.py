"""Experimental native MuJoCo force laws on audited bilateral thumb paths."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from body_cpu import digest

NAMES = ("APB", "FPB", "ADPt", "ADPo")


def parameters(folder):
    source = folder / "ms-muscle.xml"
    if (
        digest(source)
        != "cbebbef44e5c910b42c9b6f76dfb3d0d1036efcf039ca859c0a918dce7944e8b"
    ):
        raise ValueError("muscle table")
    tree = ET.parse(source)
    model = ET.fromstring(
        '<mujoco><default><default class="muscle"><muscle ctrllimited="true" ctrlrange="0 1"/></default></default><worldbody><body><joint type="slide"/><geom type="sphere" size=".01"/></body></worldbody><actuator/></mujoco>'
    )
    model.find(".//joint").set("name", "length")
    for n in NAMES:
        e = tree.find(f".//general[@name='{n}']")
        if e.attrib.pop("tendon") != n + "_tendon":
            raise ValueError(n)
        e.set("joint", "length")
        model.find("actuator").append(e)
    ref = mj.MjModel.from_xml_string(ET.tostring(model, encoding="unicode"))
    if (
        not np.all(ref.actuator_gaintype == mj.mjtGain.mjGAIN_MUSCLE)
        or min(ref.actuator_gainprm[:, 2]) <= 0
    ):
        raise ValueError("gain")
    return ref


class Thumb:
    def __init__(self, m, folder):
        self.ref = parameters(folder)
        self.names = [f"thumb_{s}_{n}" for s in "rl" for n in NAMES]
        self.ids = [m.tendon(n).id for n in self.names]

    def matrix(self, m, d):
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        return -J[self.ids]

    def forces(self, L, V, U):
        ref = self.ref
        F = []
        for i, (l, v, u) in enumerate(zip(L, V, U, strict=True)):
            j = i % 4
            rng = ref.actuator_lengthrange[j]
            gain = mj.mju_muscleGain(l, v, rng, 1.0, ref.actuator_gainprm[j, :9])
            bias = mj.mju_muscleBias(l, rng, 1.0, ref.actuator_biasprm[j, :9])
            F.append(-gain * u - bias)
        if len(F) != 8 or min(F) < 0 or not np.isfinite(F).all():
            raise ValueError("thumb force")
        return np.array(F)
