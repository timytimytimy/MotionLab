"""Local OpenSim reference transfer. No coupling, retuning or extra torques."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import digest, project
from spine_load import build, evaluate

SHA = "2c202709deaf3c1ef85e0c528dd2933915b5c24e43311d88a40384400fb303d8"
NAMES = ("rect_abd_r", "rect_abd_l", "EO1_r", "EO1_l")


def reference(path):
    import opensim as os

    if digest(path) != SHA:
        raise ValueError("unexpected lumbar donor")
    os.Logger.setLevelString("error")
    m = os.Model(str(path))
    state = m.initSystem()
    c = m.getCoordinateSet().get("L1_T12_Flex_Ext")
    muscles = {n: m.getMuscles().get(n) for n in NAMES}
    out = {
        n: dict(
            fiber=a.getOptimalFiberLength(),
            slack=a.getTendonSlackLength(),
            fmax=a.getMaxIsometricForce(),
            curve=[],
        )
        for n, a in muscles.items()
    }
    for deg in range(-24, 25):
        c.setValue(state, np.deg2rad(deg))
        for a in muscles.values():
            a.setActivation(state, 0)
        m.equilibrateMuscles(state)
        m.realizeDynamics(state)
        for n, a in muscles.items():
            out[n]["curve"].append(
                [
                    deg,
                    a.getLength(state),
                    a.getPassiveFiberForce(state),
                    a.getActivation(state),
                    a.computeMomentArm(state, c),
                ]
            )
    return out


@contextmanager
def mapped(ref, mode="curve", shoulders=False, *, knee=None, trunk=None):
    if mode not in ("stock", "rect", "eo", "length", "curve"):
        raise ValueError(mode)
    if mj.get_mjcb_act_bias() is not None:
        raise RuntimeError("use a dedicated process")
    if trunk is not None:
        if shoulders or knee is None:
            raise ValueError("use knee fixture with native shoulder rhythm")
        from trunk_frames import variant

        m = variant(knee.parent, trunk)
    elif knee is None:
        m = build(False, shoulders)
    else:
        if shoulders:
            raise ValueError("unvalidated shoulder variant")
        from knee_frames import candidate

        m = candidate(knee)
    if any(m.joint(j).name.startswith("T12_L1") for j in m.eq_obj1id):
        raise ValueError("coupled spine")
    d = mj.MjData(m)
    project(m, d)
    tables = {}
    for n, item in ref.items():
        if (
            mode == "stock"
            or (mode == "rect" and n.startswith("EO"))
            or (mode == "eo" and n.startswith("rect"))
        ):
            continue
        a = m.actuator(n)
        rows = np.array(item["curve"])
        scale = d.actuator_length[a.id] / rows[rows[:, 0] == 0, 1].item()
        for p in (a.gainprm, a.biasprm):
            p[:2] = (a.lengthrange / scale - item["slack"]) / item["fiber"]
        if mode == "curve":
            train = rows[::2]
            if not np.all(np.diff(train[:, 1]) > 0):
                raise ValueError(n)
            tables[a.id] = (
                train[:, 1] * scale,
                train[:, 2] * a.gainprm[2] / item["fmax"],
            )
            m.actuator_biastype[a.id] = mj.mjtBias.mjBIAS_USER

    def passive(model, data, i):
        x, y = tables[i]
        length = data.actuator_length[i]
        if length < x[0] and y[0] < 1e-6:
            return 0.0
        if not x[0] <= length <= x[-1]:
            raise ValueError(f"outside donor support {i}: {length}")
        return -float(np.interp(length, x, y))

    if tables:
        mj.set_mjcb_act_bias(passive)
    try:
        yield m
    finally:
        if tables:
            mj.set_mjcb_act_bias(None)


def inspect(m, ref):
    d = mj.MjData(m)
    rows = []
    for deg in (-9, -5, -1, 0, 1, 5, 9):
        d.joint("T12_L1_FE").qpos[0] = np.deg2rad(deg)
        project(m, d)
        for n in NAMES:
            a = m.actuator(n)
            length = d.actuator_length[a.id]
            f = np.diff(a.lengthrange).item() / np.diff(a.gainprm[:2]).item()
            t = a.lengthrange[0] - f * a.gainprm[0]
            direct = np.linalg.norm(
                d.site(n + "_" + n + "-P1").xpos - d.site(n + "_" + n + "-P2").xpos
            )
            donor = ref[n]
            _, dl, df, act, arm = donor["curve"][deg + 24]
            rows.append(
                dict(
                    name=n,
                    deg=deg,
                    length_m=length,
                    straight_m=direct,
                    fiber_m=f,
                    slack_m=t,
                    norm_length=(length - t) / f,
                    passive_N=-d.actuator_force[a.id],
                    fmax_N=a.gainprm[2],
                    donor_m=dl,
                    donor_N=df,
                    donor_fmax_N=donor["fmax"],
                    donor_activation=act,
                    donor_arm_m=arm,
                )
            )
    return rows


def experiments(path, mode):
    ref = reference(path)
    with mapped(ref, mode) as m:
        yield dict(mode=mode, scan=inspect(m, ref))
        for ms in (2, 1) if mode in ("length", "curve") else (2,):
            for kg in (0, 5, 10, 20, 40) if mode == "length" else (0,):
                yield dict(mode=mode, **evaluate(m, ms, kg))
    if mode == "length":
        with mapped(ref, mode, True) as m:
            for kg in (0, 20):
                yield dict(mode="independent_shoulders", **evaluate(m, 2, kg))


if __name__ == "__main__":
    for row in experiments(Path(sys.argv[1]), sys.argv[2]):
        print(json.dumps(row, allow_nan=False), flush=True)
