"""Independent signed force partition and conservative clearance of both supports."""

import mujoco as mj
import numpy as np
from trc_grasp import hand


def clearance(m, d, gear):
    # The distance between the infinite axes lower-bounds distance between
    # any two points on the finite axes. The pads' axes are parallel to X.
    R = np.empty(9)
    mj.mju_quat2Mat(R, d.qpos[-4:])
    normal = np.cross(np.array([1.0, 0, 0]), R.reshape(3, 3)[:, 2])
    if np.linalg.norm(normal) < 1e-8:
        raise ValueError("bar parallel to supports")
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal = -normal
    gaps = []
    for g in gear.blocks:
        if abs(abs(d.geom_xmat[g, 2]) - 1) > 1e-10:
            raise ValueError("support axis")
        gaps.append(
            (d.qpos[-7:-4] - d.geom_xpos[g]) @ normal
            - m.geom_size[g, 0]
            - m.geom_size[gear.geom, 0]
        )
    return 1000 * min(gaps)


def partition(m, d, gear):
    z = {
        "right": 0.0,
        "left": 0.0,
        "back": 0.0,
        "head": 0.0,
        "pelvis": 0.0,
        "thorax": 0.0,
        "scapula_l": 0.0,
        "scapula_r": 0.0,
        "other_bench": 0.0,
    }
    for i, c in enumerate(d.contact):
        if c.efc_address < 0:
            continue
        a, b = c.geom
        if gear.geom in c.geom:
            g = a if b == gear.geom else b
            if g in gear.blocks:
                continue
            key = {"r": "right", "l": "left"}.get(hand(m, g), "back")
            sign = 1 if b == gear.geom else -1
        elif gear.bench in c.geom:
            g = a if b == gear.bench else b
            key = m.body(m.geom_bodyid[g]).name
            if key not in ("head", "pelvis", "thorax", "scapula_l", "scapula_r"):
                key = "other_bench"
            sign = 1 if a == gear.bench else -1
        else:
            continue
        u = np.empty(6)
        mj.mj_contactForce(m, d, i, u)
        z[key] += sign * (c.frame.reshape(3, 3).T @ u[:3])[2]
    bar = z["left"] + z["right"] + z["back"]
    if (
        abs(bar - gear.reactions[2, 2]) > 1e-7
        or abs(sum(z.values()) - bar - gear.reactions[3, 2]) > 1e-7
    ):
        raise ValueError("contact accounting")
    return z


def clear_step(row):
    return (
        not row["axes"]
        and min(row["start_gap_mm"], row["end_gap_mm"]) > 0
        and max(abs(row["block_l"]), abs(row["block_r"])) == 0
        and row["remote_mm"] == 0
        and row["right"] > 0
        and row["left"] > 0
        and row["back"] == 0
    )


def summarize(rows, plan):
    if not rows or any(r["axes"] for r in rows[:-1]):
        raise ValueError("termination")
    valid = [r for r in rows if not r["axes"]]
    if not valid:
        raise ValueError("no legal sample")
    first, last = rows[0], rows[-1]
    dead = first["variant"] in ("sumo", "conventional")
    peak = max(x["human_on_bar"] for x in valid)
    longest = run = 0
    cleared = []
    if dead:
        for x in valid:
            if clear_step(x):
                run += 1
                longest = max(longest, run)
                cleared.append(x)
            else:
                run = 0
    h = first["dt_ms"]
    return {
        "variant": first["variant"],
        "kg": first["kg"],
        "plan_kg": plan,
        "dt_ms": h,
        "valid_ms": valid[-1]["ms"],
        "stop_ms": last["ms"],
        "axes": last["axes"],
        "peak_human_N": peak,
        "peak_percent": 100 * peak / (first["kg"] * 9.81),
        "peak_depth_mm": max(x["depth_mm"] for x in valid),
        "max_bar_err_Ns": max(x["error_Ns"] for x in rows),
        "max_body_err_Ns": max(x["body_err_Ns"] for x in rows),
        "bilateral_clear_ms": longest * h if dead else None,
        "peak_gap_mm": max((x["end_gap_mm"] for x in cleared), default=None),
        "last_height_delta_mm": valid[-1]["bar_mm"],
        "last_left_N": valid[-1]["left"],
        "last_right_N": valid[-1]["right"],
        "peak_left_blade_N": max(x["scapula_l"] for x in valid),
        "peak_right_blade_N": max(x["scapula_r"] for x in valid),
        "peak_head_N": max(x["head"] for x in valid),
        "simultaneous_ms": sum(
            min(x[k] for k in ("head", "pelvis", "thorax", "scapula_l", "scapula_r"))
            > 0
            for x in valid
        )
        * h,
    }
