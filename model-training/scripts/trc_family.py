"""Audit signed, family-level nominal moments and attachment scales in native neutral postures."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_cpu import SOURCE
from d0_chart import Source
from dn_case import load
from joint_source import checked
from mechanics import arms
from native_report import save


def family(name):
    for prefix in (
        "IL_R",
        "LTpT_R",
        "LTpT_T",
        "QL",
        "IL_L",
        "EO",
        "IO",
        "rect_abd",
        "LD_",
    ):
        if name.startswith(prefix):
            return prefix
    return "other"


def summary(model, items):
    for key in sorted({family(n) for n, r, f in items}):
        group = [(r, f) for n, r, f in items if family(n) == key]
        r, f = np.array(group).T
        if not np.isfinite([r, f]).all() or min(f) <= 0:
            raise ValueError("bad force scale")
        yield {
            "model": model,
            "family": key,
            "count": len(f),
            "positive": int(sum(r > 1e-8)),
            "negative": int(sum(r < -1e-8)),
            "sum_fmax_N": sum(f),
            "gross_extension_Nm": np.maximum(r, 0) @ f,
            "gross_flexion_Nm": np.maximum(-r, 0) @ f,
        }


def run(folder):
    model = Source(folder)
    m, d = model.m, model.d
    mj.mj_fwdPosition(m, d)
    col = m.joint("T12_L1_FE").dofadr[0]
    axis = arms(m, d, np.eye(m.nv)[:, col])
    stock = mj.MjModel.from_xml_path(str(SOURCE))
    raw = load(folder)[0]["muscles"]
    for label in ("M416", "MM_scale_only"):
        group = []
        for a in raw:
            n = a["name"]
            lever = axis[m.actuator(n).id]
            if abs(lever) < 1e-8 and family(n) == "other":
                continue
            f = (
                a["max_isometric_force"]
                if label == "M416"
                else stock.actuator(n).gainprm[2]
            )
            group.append((n, lever, f))
        yield from summary(label, group)
    os.Logger.setLevelString("error")
    o = os.Model(str(checked(folder, "torso")))
    s = o.initSystem()
    c = o.getCoordinateSet().get("L1_T12_Flex_Ext")
    group = []
    for a in o.getMuscles():
        n = a.getName()
        lever = a.computeMomentArm(s, c)
        if abs(lever) < 1e-8 and family(n) == "other":
            continue
        group.append((n, lever, a.getMaxIsometricForce()))
    yield from summary("OpenSim", group)


if __name__ == "__main__":
    folder, dest = map(Path, sys.argv[1:])
    save(dest, "families", list(run(folder)))
