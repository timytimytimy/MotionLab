"""Compare source motion, independently replayed excitation and state-only policy."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from squat_view import BG, BLUE, GOLD, GREY, PINK, TEAL, WHITE, text, video
from web_technique import measure
from whole_body_replay import renderer


def frames(
    scene, runs, goal, out, *, labels=None, failed=False, plans=False, policy_label=None
):
    m = scene.m
    cols = [m.joint("hip_flexion_" + s).qposadr[0] for s in "rl"]
    joints = [
        [m.joint(name + "_" + s).qposadr[0] for s in "rl"]
        for name in ("ankle_angle", "knee_angle", "hip_flexion")
    ]
    end = max(len(a["qpos"]) for a in runs) - 1
    widths = labels is not None
    labels = labels or [
        "Web 参考  ·  仅运动学",
        "438 路兴奋独立重放",
        "BC  ·  无动作参考",
    ]
    single = widths and len(runs) == 1
    high = single and str(runs[0].get("knee_model", "legacy")) != "legacy"
    if single:
        runs = runs * 3
        labels = ["侧面", labels[0], "正面"]
    peaks = [int(a["depth"].argmax()) for a in runs]
    timeout = failed and str(runs[0]["reason"]) == "timeout"
    contact_peak = False
    if failed and not timeout:
        if not high or str(runs[0]["reason"]) != "fall":
            raise ValueError("expected a failed high-flexion plan")
        force = runs[0]["tissue"][:, [0, 2]].sum(axis=1)
        contact_peak = force.max() > 0
        if contact_peak:
            peaks = [int(force.argmax()) // 20 + 1] * len(runs)
    timeline = []
    for t in [*range(0, end, 4), end, *range(end + 1, end + 36)]:
        timeline.append((t, None))
        if widths and t == 4 * (max(peaks) // 4):
            # Inspect the same physical state from the side and front.
            timeline.extend(
                (max(peaks), angle)
                for angle in [*range(30, -1, -3), *range(0, 91, 3), *range(90, 32, -3)]
            )
    for t, angle in timeline:
        frame = Image.new("RGB", (1600, 1000), BG)
        draw = ImageDraw.Draw(frame)
        text(
            draw,
            48,
            38,
            f"MotionLab    /    {policy_label}    ·    无动作参考"
            if policy_label
            else "MotionLab    /    438 路肌肉兴奋搜索    ·    手臂平衡对照"
            if plans
            else "MotionLab    /    兴奋序列搜索    ·    站稳超时，未入训练集"
            if timeout
            else "MotionLab    /    兴奋序列搜索    ·    跌倒，未入训练集"
            if failed
            else "MotionLab    /    高屈膝模型    ·    438 路肌肉 BC"
            if high
            else "MotionLab    /    同一 BC 模型    ·    无动作参考"
            if widths
            else f"MotionLab    /    徒手蹲起    ·    {goal} mm",
            35,
        )
        text(
            draw,
            1548,
            46,
            (
                "各自最低点    /    "
                if angle is not None and not single
                else f"{min(t, end) * 0.01:.2f} s    /    "
            )
            + (
                ("接触峰值" if contact_peak else "底部定格")
                if angle is not None
                else "3 倍慢放"
                if t <= end
                else "结束定格"
            ),
            24,
            GREY,
            "ra",
        )
        for j, (a, label, color) in enumerate(
            zip(runs, labels, [BLUE, GOLD, TEAL][: len(runs)], strict=True)
        ):
            x = 275 + 525 * j if len(runs) == 3 else 430 + 740 * j
            i = peaks[j] if angle is not None else min(t, len(a["qpos"]) - 1)
            q = a["qpos"][i]
            scene.d.qpos[:] = q
            mj.mj_kinematics(m, scene.d)
            mj.mj_comPos(m, scene.d)
            view = (0, 32, 90)[j] if single else (32 if widths else 5)
            if angle is not None and (not single or j == 1):
                view = angle
            elif not single or j == 1:
                view += max(t - end, 0) * (1.6 if widths else 2)
            pic = scene.render(
                q,
                a["act"][i, :416] if j or widths else np.zeros(416),
                scene.d.subtree_com[1].copy(),
                [],
                view,
            )
            frame.paste(
                pic.resize((480, 544), Image.Resampling.LANCZOS), (x - 240, 165)
            )
            text(draw, x, 121, label, 28, color, "ma")
            if plans:
                wrist = np.mean(
                    [
                        scene.d.body("capitate_" + side).xpos[0]
                        - scene.d.body("humerus_" + side).xpos[0]
                        for side in "rl"
                    ]
                )
                text(
                    draw, x, 171, f"腕相对肩前移 {1000 * wrist:+.0f} mm", 22, GOLD, "ma"
                )
            if high:

                def degrees(names, q=q):
                    return np.rad2deg(q[[m.joint(n).qposadr[0] for n in names]])

                yaw = -degrees(["hip_rotation_r", "hip_rotation_l"]).mean()
                abd = -degrees(["hip_adduction_r", "hip_adduction_l"]).mean()
                links = [
                    "flex_extension",
                    "L4_L5_FE",
                    "L3_L4_FE",
                    "L2_L3_FE",
                    "L1_L2_FE",
                    "T12_L1_FE",
                ]
                change = degrees(links, a["qpos"][0]) - degrees(links)
                metrics = [
                    f"腰椎屈曲变化 {change[:-1].sum():+.1f}°",
                    f"T12–L1 屈曲变化 {change[-1]:+.1f}°",
                    f"髋外展 {abd:.1f}°    /    {'外旋' if yaw >= 0 else '内旋'} {abs(yaw):.1f}°",
                ]
                text(draw, x, 173, metrics[j], 23, GOLD, "ma")
            hip = np.rad2deg((q - a["qpos"][0])[cols]).mean()
            if widths:
                ankle, knee, flexion = np.rad2deg(q[joints]).mean(axis=1)
                gap = 1000 * np.mean(
                    [
                        scene.d.body("femur_" + side).xpos[2]
                        - scene.d.body("tibia_" + side).xpos[2]
                        for side in "rl"
                    ]
                )
                text(
                    draw,
                    x,
                    659,
                    f"髋中心{'高' if gap >= 0 else '低'}于膝 {abs(gap):.1f} mm",
                    24,
                    TEAL if gap < 0 else GREY,
                    "ma",
                )
                text(
                    draw,
                    x,
                    740,
                    f"踝背屈 {ankle:.1f}°    /    屈膝 {knee:.1f}°",
                    25,
                    WHITE,
                    "ma",
                )
            text(
                draw,
                x,
                700,
                f"屈髋 {flexion:.1f}°    /    下降 {a['depth'][i]:.1f} mm"
                if widths
                else f"屈髋 {hip:+.1f}°    /    下降 {a['depth'][i]:.1f} mm",
                26,
                color,
                "ma",
            )
            line = [
                (x - 200 + 400 * k / end, 790 + 92 * d / max(80, goal))
                for k, d in enumerate(a["depth"][: i + 1])
            ]
            if len(line) > 1:
                draw.line(line, color, width=4)
            if angle is not None and "ankle_l_ms" in a:
                text(
                    draw,
                    x,
                    898,
                    f"全程踝限位受力    左 {a['ankle_l_ms']:g} / 右 {a['ankle_r_ms']:g} ms",
                    20,
                    GOLD,
                    "ma",
                )
            if i == len(a["qpos"]) - 1 and (j or widths):
                ok = str(a["reason"]) == "recovered"
                text(
                    draw,
                    x,
                    885,
                    "恢复站稳" if ok else "未通过",
                    23,
                    TEAL if ok else PINK,
                    "ma",
                )
        if high:
            data = runs[0]["tissue"]
            window = data[max(0, min(t, end) - 1) * 20 : max(1, min(t, end)) * 20]
            right, left = window[:, [0, 2]].max(axis=0)
            text(
                draw,
                1554,
                941,
                f"大腿小腿接触估计    左 {left:.1f} N / 右 {right:.1f} N",
                22,
                GOLD,
                "ra",
            )
        text(
            draw,
            46,
            941,
            "角度为模型关节绝对角度，双侧取平均。曲线向下代表重心下降。"
            if widths
            else "角度相对各自站姿，双侧取平均。曲线向下代表重心下降。结束后定格旋转。",
            22,
            WHITE,
        )
        if (widths and angle == 30) or (not widths and t == 4 * round(peaks[0] / 4)):
            frame.save(out / "bottom.png")
        if angle in (0, 90):
            frame.save(out / ("side.png" if angle == 0 else "front.png"))
        for _ in range(3 if t <= end and angle is None else 1):
            yield frame


def plan_comparison(paths, labels, out):
    from high_knee import check_model

    if len(paths) not in (2, 3) or len(paths) != len(labels):
        raise ValueError("expected matched labels for two or three plans")
    runs = []
    for path in paths:
        with np.load(path) as data:
            check_model(data)
            a = dict(data)
        if runs:
            for key in ("stance", "goal_mm", "names"):
                np.testing.assert_array_equal(a[key], runs[0][key])
            np.testing.assert_array_equal(a["qpos"][0], runs[0]["qpos"][0])
        a["depth"] = np.r_[0, a["depth"]]
        runs.append(a)
    out.mkdir(parents=True, exist_ok=False)
    with renderer(runs[0]["names"]) as scene:
        video(
            out / "plans.mp4",
            frames(
                scene, runs, int(runs[0]["goal_mm"]), out, labels=labels, plans=True
            ),
        )


def failed_replay(path, out):
    from high_knee import check_model

    with np.load(path) as f:
        check_model(f)
        a = dict(f)
    a["depth"] = np.r_[0, a["depth"]]
    out.mkdir(parents=True, exist_ok=True)
    with renderer(a["names"]) as scene:
        video(
            out / "attempt.mp4",
            frames(
                scene, [a], int(a["goal_mm"]), out, labels=["未通过验收"], failed=True
            ),
        )


def main(root, out, goal, style=35):
    runs = []
    for path in [
        root / f"native/native-{style}-{goal}.npz",
        out / "verified.npz",
        out / "bc.npz",
    ]:
        with np.load(path) as f:
            runs.append(dict(f))
    ref = runs[0]
    with renderer(runs[1]["names"]) as scene, (out / "metrics.csv").open("w") as file:
        writer = None
        for name, a in zip(("web", "replay", "bc"), runs, strict=True):
            if name != "web" and str(a["reason"]) != "recovered":
                continue
            r, _, _ = measure(scene.m, scene.d, a)
            if writer is None:
                writer = csv.DictWriter(file, ["run", *r], lineterminator="\n")
                writer.writeheader()
            writer.writerow(dict(run=name, **r))
        ref["depth"] = 1000 * (ref["com"][0, 2] - ref["com"][:, 2])
        for a in runs[1:]:
            np.testing.assert_array_equal(a["names"], runs[1]["names"])
            a["depth"] = np.r_[0, a["depth"]]
        video(out / "compare.mp4", frames(scene, runs, goal, out))


def failure_view(root):
    from explore_replay import frames

    cols = [
        ("deep31", "模板 31", BLUE),
        ("h321", "模板 35", GOLD),
        ("deep39", "模板 39", TEAL),
        ("cent35", "模板 35 + 重心目标", PINK),
    ]
    with np.load(root / "h321.npz") as f, renderer(f["names"]) as scene:
        video(
            root / "failures.mp4",
            frames(
                scene,
                root,
                f["names"],
                cols,
                [(None, "321 mm    /    未通过的物理候选", "未进入行为克隆")],
                321,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("goal", type=int)
    p.add_argument("--style", type=int, default=35)
    p.add_argument("--failures", action="store_true")
    args = vars(p.parse_args())
    if args.pop("failures"):
        failure_view(args["root"])
    else:
        main(**args)
