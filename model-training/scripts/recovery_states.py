"""Read-only kinematics and matched pre-intervention checks on private observations."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from balance_review import load
from bridge_pair import write
from dip_balance import foot
from dip_policy import Dip
from recovery_pair import fixture

FIELDS = [
    "ms",
    "drop_mm",
    "dx_mm",
    "vx_mm_s",
    "pitch_deg",
    "pitch_speed_deg_s",
    "T12_L1_deg",
    "lumbar_deg",
    "hip_r_deg",
    "knee_r_deg",
    "ankle_r_deg",
    "bottom",
    "lock",
    "T12_demand",
    "lumbar_demand",
    "T12_pitch_derivative",
    "lumbar_pitch_derivative",
]


def kinematics(e, o):
    b = e.body
    m = b.m
    d = mj.MjData(m)
    names = b.session.cache["reset"][1].names
    ids = [names.index(n) for n in ("T12_L1_FE", "flex_extension")]
    v = np.zeros((3, m.nv))
    rows = []
    for k, x in enumerate(o):
        d.qpos[:] = x[:136]
        d.qvel[:] = x[136:271]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_comVel(m, d)
        mj.mj_subtreeVel(m, d)
        R = d.body("torso").xmat.reshape(3, 3)
        com = d.subtree_com[1]
        if not k:
            initial = R.copy()
            z = com[2]
        rel = R @ initial.T
        mj.mj_jacBody(m, d, None, v, m.body("torso").id)
        pitch = np.arctan2(rel[0, 2], rel[2, 2])
        angular = v[1] @ d.qvel
        joints = [
            d.joint(n).qpos[0]
            for n in (
                "T12_L1_FE",
                "flex_extension",
                "hip_flexion_r",
                "knee_angle_r",
                "ankle_angle_r",
            )
        ]
        demand = e.h.A[ids] @ (x[709:1147] - b.bias)
        rows.append(
            [
                10 * k,
                1000 * (z - com[2]),
                1000 * (com[0] - foot(d)[0]),
                1000 * d.subtree_linvel[1, 0],
                *np.degrees([pitch, angular, *joints]),
                int(x[-4]),
                round(x[-3] * 50),
                *demand,
                *(v[1] @ e.h.mapping)[ids],
            ]
        )
    return np.round(rows, 9).tolist()


def read(p):
    with np.load(p.with_suffix(".npz")) as z:
        return z["obs"]


def matches(a, b):
    i = next(i for i, x in enumerate(a) if x[-4])
    np.testing.assert_array_equal(a[: i + 1], b[: i + 1])
    if len(b) <= i + 1 or np.array_equal(a[i + 1], b[i + 1]):
        raise ValueError("intervention")
    return i


def run(old, source, folder):
    e = Dip(fixture(source, "bridge")[0])
    try:
        e.reset(seed=7)
        summary = {}
        base = {}
        for task in ("dip", "bridge"):
            for ms in (0.5, 0.25):
                name = f"{task}-original-{ms}-0"
                file = (
                    old / f"warm-dip-{ms}" if task == "dip" else source / f"closed-{ms}"
                )
                o = read(file.parent / (file.name + ".npz"))
                rec = load(file.parent, file.name)
                if len(o) != rec["valid"] + 1:
                    raise ValueError("reference length")
                base[name] = o
                summary[name] = {
                    "trace": kinematics(e, o),
                    "reason": rec["reason"],
                    "stop_ms": rec["stop_ms"],
                    "success": rec["success"],
                }
        for p in sorted(folder.glob("*.npz")):
            parts = p.stem.split("-", 2)
            if parts[0] not in ("bridge", "dip"):
                continue
            o = read(p)
            base[p.stem] = o
            rec = load(folder, p.stem)
            if len(o) != rec["valid"] + 1:
                raise ValueError("accepted length")
            summary[p.stem] = {
                "trace": kinematics(e, o),
                "reason": rec["reason"],
                "stop_ms": rec["stop_ms"],
                "success": rec["success"],
            }
        for name, o in base.items():
            task, mode, condition = name.split("-", 2)
            if mode != "original":
                ref = base[f"{task}-original-{condition}"]
                summary[name]["paired_windows"] = matches(ref, o)
            print(
                name,
                summary[name].get("paired_windows"),
                summary[name]["trace"][-1][:13],
                flush=True,
            )
        write(folder / "states.json", {"columns": FIELDS, "cases": summary})
    finally:
        e.close()


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
