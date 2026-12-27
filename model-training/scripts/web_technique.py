"""Ankle-relative sagittal motion at the lowest COM. Analysis only."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, GREY, PINK, TEAL, WHITE, text
from whole_body_replay import renderer


def closure(hip, knee, ankle):
    """3D segment angle at the knee, and hip-to-ankle distance (not soft-tissue clearance)."""
    u, v = hip - knee, ankle - knee
    if min(np.linalg.norm(u), np.linalg.norm(v)) < 1e-8:
        raise ValueError("degenerate leg")
    return np.degrees(
        np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)
    ), 1000 * np.linalg.norm(hip - ankle)


def joint_metrics(m, q, k):
    """Bilateral mean at COM minimum and worst-side margin over all recorded frames."""
    result = {}
    for key, name in (
        ("ankle", "ankle_angle"),
        ("knee", "knee_angle"),
        ("hip", "hip_flexion"),
    ):
        joints = [m.joint(name + "_" + s) for s in "rl"]
        angles = np.rad2deg(q[:, [j.qposadr[0] for j in joints]])
        upper = np.rad2deg([j.range[1] for j in joints])
        result[key + "_start_deg"] = angles[0].mean()
        result[key + "_bottom_deg"] = angles[k].mean()
        result[key + "_min_margin_deg"] = (upper - angles).min()
    return result


def hip_planes(m, q, k):
    """OpenSim hip coordinates. Positive values denote outward motion."""
    result = {}
    for source, label in (
        ("hip_adduction", "abduction"),
        ("hip_rotation", "external_rotation"),
    ):
        for side in "rl":
            idx = m.joint(source + "_" + side).qposadr[0]
            for phase, i in (("start", 0), ("bottom", k)):
                result[f"hip_{label}_{phase}_{side}_deg"] = -np.degrees(q[i, idx])
    return result


def shin_tilt(shin, foot):
    """Knee-to-ankle line from vertical in each foot's sagittal plane."""
    length = np.linalg.norm(foot[:2])
    if length <= 1e-10 or shin[2] <= 0:
        raise ValueError("undefined weight-bearing direction")
    return np.degrees(np.arctan2(shin[:2] @ foot[:2] / length, shin[2]))


def arm_reach(m, d, q):
    """Wrist relative to ipsilateral shoulder, world +X forward, +Z up."""
    d.qpos[:] = q
    mj.mj_kinematics(m, d)
    spans = np.array(
        [
            d.body("capitate_" + side).xpos - d.body("humerus_" + side).xpos
            for side in "rl"
        ]
    )
    return 1000 * spans.mean(axis=0)[[0, 2]]


def measure(m, d, a):
    q = a["qpos"]
    if "depth" in a:
        if str(a["reason"]) != "recovered":
            raise ValueError("failed episode")
        depth = np.r_[0, a["depth"]]
    else:
        depth = (a["com"][0, 2] - a["com"][:, 2]) * 1000
    if len(depth) != len(q):
        raise ValueError("unsynchronized COM")
    k = int(depth.argmax())
    idx = [
        [m.joint(j + "_" + s).qposadr[0] for s in "rl"]
        for j in ("hip_flexion", "knee_angle", "ankle_angle")
    ]
    angles = np.rad2deg(q[k, idx] - q[0, idx]).mean(1)

    def pose(row):
        d.qpos[:] = row
        mj.mj_kinematics(m, d)
        p = np.array(
            [
                np.mean([d.body(n + "_" + s).xpos for s in "rl"], axis=0)
                for n in ("talus", "tibia", "femur", "humerus")
            ]
        )
        return p[:, [0, 2]] - p[0, [0, 2]]

    forward, height = arm_reach(m, d, q[k])
    start, finish, end = pose(q[0]), pose(q[-1]), pose(q[k])
    # Report the five coupled lumbar coordinates separately from independent T12/L1.
    fe = [
        m.joint(n).qposadr[0]
        for n in ("flex_extension", "L4_L5_FE", "L3_L4_FE", "L2_L3_FE", "L1_L2_FE")
    ]
    lumbar = -np.rad2deg(q[:, fe] - q[0, fe]).sum(axis=1)
    t12 = m.joint("T12_L1_FE").qposadr[0]
    junction = -np.rad2deg(q[:, t12] - q[0, t12])
    fold, span = np.mean(
        [
            closure(*[d.body(n + "_" + side).xpos for n in ("femur", "tibia", "talus")])
            for side in "rl"
        ],
        axis=0,
    )
    shank = {}
    for side in "rl":
        shin = d.body("tibia_" + side).xpos - d.body("talus_" + side).xpos
        foot = d.body("toes_" + side).xpos - d.body("calcn_" + side).xpos
        shank["shin_tilt_" + side + "_deg"] = shin_tilt(shin, foot)
        lateral = np.array([-foot[1], foot[0]]) / np.linalg.norm(foot[:2])
        shank["knee_outward_" + side + "_mm"] = (
            (1 if side == "l" else -1) * 1000 * (shin[:2] @ lateral)
        )

    def lean(p):
        return np.degrees(np.arctan2(*(p[3] - p[2])))

    return (
        {
            "frame": k,
            "wrist_forward_mm": forward,
            "wrist_height_mm": height,
            "fold_deg": fold,
            "hip_ankle_mm": span,
            **joint_metrics(m, q, k),
            **shank,
            **hip_planes(m, q, k),
            "peak_lumbar_flexion_delta_deg": lumbar.max(),
            "t12_l1_delta_deg": junction[k],
            "thoracolumbar_delta_deg": (lumbar + junction)[k],
            "max_abs_thoracolumbar_delta_deg": abs(lumbar + junction).max(),
            "peak_abs_t12_l1_delta_deg": abs(junction).max(),
            "drop_mm": depth[k],
            "final_drop_mm": depth[-1],
            "lumbar_flexion_delta_deg": lumbar[k],
            "final_lumbar_delta_deg": lumbar[-1],
            "final_lean_delta_deg": lean(finish) - lean(start),
            "hip_height_mm": 1000
            * np.mean([d.body("femur_" + side).xpos[2] for side in "rl"]),
            "hip_above_knee_mm": 1000 * (end[2, 1] - end[1, 1]),
            "hip_deg": angles[0],
            "knee_deg": angles[1],
            "ankle_deg": angles[2],
            "hip_forward_mm": 1000 * (end - start)[2, 0],
            "knee_forward_mm": 1000 * (end - start)[1, 0],
            "lean_deg": lean(end) - lean(start),
        },
        start,
        end,
    )


def compare(out):
    img = Image.new("RGB", (1120, 830), BG)
    draw = ImageDraw.Draw(img)
    text(draw, 44, 35, "60 mm 任务    /    重心最低点的侧面姿态", 32)
    text(
        draw,
        44,
        94,
        "面朝右侧    ·    灰线为各自起始姿态    ·    对齐踝关节，双侧取平均",
        21,
        GREY,
    )
    with (
        np.load(out / "warm60/after.npz") as f,
        renderer(f["names"]) as scene,
        (out / "technique.csv").open("w") as file,
    ):
        writer = None
        for goal in [40, 60]:
            for tag in [
                f"native/native-35-{goal}",
                f"warm{goal}/verified",
                f"warm{goal}/bc",
                f"warm{goal}/after",
                f"fade{goal}/after",
            ]:
                with np.load(out / (tag + ".npz")) as a:
                    r, start, end = measure(scene.m, scene.d, a)
                if writer is None:
                    writer = csv.DictWriter(file, ["run", *r], lineterminator="\n")
                    writer.writeheader()
                writer.writerow({"run": tag, **r})
                if tag not in ["native/native-35-60", "warm60/after"]:
                    continue
                policy = tag.startswith("warm")
                x = 805 if policy else 280
                c = PINK if policy else TEAL
                text(
                    draw,
                    x,
                    155,
                    "辅助示范 BC + PPO" if policy else "Web 重定向参考",
                    26,
                    c,
                    "ma",
                )
                for pose, color in [(start, GREY), (end, c)]:
                    pts = [(x + 300 * u, 632 - 300 * v) for u, v in pose]
                    draw.line(pts, fill=color, width=6)
                    for px, py in pts:
                        draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color)
                text(
                    draw,
                    x - 70,
                    400,
                    f"髋{'前移' if r['hip_forward_mm'] > 0 else '后移'} {abs(r['hip_forward_mm']):.0f} mm",
                    21,
                    c,
                    "ra",
                )
                text(
                    draw,
                    x,
                    675,
                    f"屈髋 +{r['hip_deg']:.1f}°     屈膝 +{r['knee_deg']:.1f}°",
                    25,
                    WHITE,
                    "ma",
                )
                text(draw, x, 726, f"躯干前倾变化 {r['lean_deg']:+.1f}°", 22, c, "ma")
    text(
        draw,
        44,
        784,
        "线段连接踝、膝、髋和肩。角度相对起始站姿。参考仅用于对照，不代表唯一正确技术。",
        19,
        GREY,
    )
    img.save(out / "technique.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    compare(parser.parse_args().out)
