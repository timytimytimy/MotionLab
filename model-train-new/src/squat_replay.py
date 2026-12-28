"""Two fixed-camera views of one verified, uninterrupted muscle rollout."""

import argparse
import ctypes as ct
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from graphics import BG, BLUE, GREY, GRID, TEAL, WHITE, Scene, text, video
from physics import mj, model
from validation import score


def plot(g, x, y, w, h, data, mark, k, limit, color):
    top, bottom = limit
    X = x + np.arange(len(data)) * w / (len(data) - 1)
    Y = y + (data - top) * h / (bottom - top)
    mid = y + (mark - top) * h / (bottom - top)
    for a in np.arange(x, x + w - 4, 12):
        g.line((a, mid, a + 5, mid), fill=GREY)
    if k:
        g.line(list(zip(X[: k + 1], Y[: k + 1])), fill=color, width=4)
    g.ellipse([X[k] - 5, Y[k] - 5, X[k] + 5, Y[k] + 5], fill=color)
    g.line((x, y + h + 6, x + w, y + h + 6), fill=GRID, width=2)


def frames(scene, run, goal, out, *, source="network", noise=0.0):
    rep = score(run, goal)
    if not rep or not all(
        r["passed"] and r["independent_excess_deg"] == 0.0 and r["depth_mm"] <= goal + 5
        for r in rep
    ):
        raise ValueError("Expected an uninterrupted run of successful repetitions")
    continuous = len(rep) > 1
    if source not in ("network", "search"):
        raise ValueError("Unknown control source")
    title = "浅蹲" if goal <= 220 else "深蹲"
    label = "神经网络独立控制" if source == "network" else "肌肉兴奋序列独立复验"
    states = run["states"]
    depth = np.r_[0, run["metrics"][:, 2]]
    bottom = int(np.argmax(depth))
    forces = run["loads"][:, :, :2].mean(1)
    total = forces.sum(1)
    weight = scene.m.body_mass.sum() * abs(scene.m.opt.gravity[2])
    bw = total / weight
    knee = np.array([scene.m.joint("knee_angle_" + s).qposadr[0] for s in "rl"])
    knees = np.degrees(states[:, knee])
    hip = np.degrees(
        states[:, [scene.m.joint("hip_flexion_" + s).qposadr[0] for s in "rl"]]
    )
    ankle = np.degrees(
        states[:, [scene.m.joint("ankle_angle_" + s).qposadr[0] for s in "rl"]]
    )
    period = int(run["period"])
    if not 0 <= noise <= 1 or (noise and source != "network"):
        raise ValueError("Invalid network noise annotation")
    note = "肌肉颜色反映模拟激活    /    金点为全身重心    /    双脚支撑力取 10 ms 均值"
    if noise:
        note += f"    /    肌肉兴奋噪声 σ = {noise:g}"
    elif continuous:
        note += "    /    全程未重置"
    n = len(depth) - 1
    scene.size = (472, 766)
    scene.scale = 369.0
    cache = {}

    def frame(i, slow):
        a = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(a)
        text(g, 40, 51, "MotionLab", 36, TEAL, "lm")
        text(
            g,
            266,
            51,
            (
                f"连续{title}  {min(max(i - 1, 0) // period + 1, len(rep))} / {len(rep)}"
                if continuous
                else f"徒手{title}"
            )
            + f"    /    354 路肌肉    /    {label}",
            29,
            WHITE,
            "lm",
        )
        text(
            g,
            1558,
            50,
            ("0.5×  慢放" if slow else "1×  原速")
            + f"       {i / 100:.2f}  /  {n / 100:.2f} s",
            24,
            WHITE,
            "rm",
        )
        g.line((40, 95, 1560, 95), fill=GRID, width=3)
        g.line((40, 95, 40 + 1520 * i / n, 95), fill=TEAL, width=3)
        if i not in cache:
            scene.d.qpos[:] = states[i, : scene.m.nq]
            mj.mj_fwdPosition(scene.m, scene.d)
            c = scene.d.subtree_com[1].copy()
            pics = []
            for az, origin in ((0, 226), (90, 230)):
                scene.origin = np.array([origin, 718.0, 0.0])
                pics.append(scene.render(states[i, -354:].clip(0, 1), c, az))
            if not slow and not continuous:
                cache[i] = pics
        else:
            pics = cache.pop(i)
        for j, (name, pic) in enumerate(zip(("侧面", "正面"), pics, strict=True)):
            a.paste(pic, (12 + 482 * j, 140))
            text(g, 246 + 482 * j, 140, name, 22, GREY, "mm")
        g.line((982, 130, 982, 899), fill=GRID, width=2)
        left, right = 1030, 1550
        text(g, left, 154, "重心下降", 25, WHITE, "lm")
        text(g, right, 154, f"{depth[i]:.1f} mm", 34, TEAL, "rm")
        plot(
            g,
            left,
            213,
            518,
            145,
            depth,
            goal,
            i,
            (-5, max(depth.max() + 10, goal + 10)),
            TEAL,
        )
        text(g, left, 389, f"目标 {goal} mm  ·  虚线", 20, GREY, "lm")
        first = max(i - 1, 0) // period * period
        text(
            g,
            right,
            389,
            f"本次最深 {depth[first : i + 1].max():.1f} mm",
            20,
            TEAL,
            "rm",
        )
        text(g, left, 462, "双脚竖直支撑力", 25, WHITE, "lm")
        text(g, right, 462, f"{total[i - 1]:.0f} N" if i else "—", 32, BLUE, "rm")
        plot(
            g,
            left,
            519,
            518,
            112,
            np.r_[bw[0], bw],
            1.0,
            i,
            (max(1.15, bw.max() + 0.02), min(0.85, bw.min() - 0.02)),
            BLUE,
        )
        text(g, left, 667, f"体重 {weight:.0f} N  ·  虚线", 20, GREY, "lm")
        if i:
            text(g, right, 667, f"{bw[i - 1]:.2f} 倍体重", 20, BLUE, "rm")
        g.line((left, 712, right, 712), fill=GRID, width=2)
        for y, name, angle in [
            (742, "髋屈", hip),
            (786, "膝屈", knees),
            (830, "踝背屈", ankle),
        ]:
            text(g, left, y, f"双侧平均{name}角", 23, GREY, "lm")
            text(g, right, y, f"{angle[i].mean():.1f}°", 28, WHITE, "rm")
        text(g, left, 874, "足部最大水平位移", 23, GREY, "lm")
        text(
            g,
            right,
            874,
            f"{run['metrics'][:i, 3].max(initial=0):.1f} mm",
            28,
            WHITE,
            "rm",
        )
        g.line((40, 920, 1560, 920), fill=GRID, width=2)
        text(
            g,
            40,
            959,
            note,
            21,
            GREY,
            "lm",
        )
        text(g, 1558, 959, "MuJoCo   ·   500 Hz", 22, TEAL, "rm")
        return a

    speeds = [(False, 4)] if continuous else [(False, 4), (True, 2)]
    for slow, stride in speeds:
        for i in [*range(0, n, stride), n]:
            img = frame(i, slow)
            if (slow or continuous) and i == stride * round(bottom / stride):
                img.save(out / "bottom.png")
            yield img
        for _ in range(29 if slow or continuous else 9):
            yield img


def failure_tick(rows, period):
    """First failing 10 ms tick, or end of the failed target/return interval."""
    for row in rows:
        if not row["pass"]:
            tick = (int(row["rep"]) - 1) * period + min(
                int(row["uninterrupted_ticks"]) + 1, int(row["attempt_ticks"])
            )
            return tick, row["first_failure"]
    return None


def paired_frames(scene, old, new, goal, out, *, ppo=None):
    """Compare verified network recordings at the exact same simulation time."""
    from deep_audit import cycles

    m, d = scene.m, scene.d
    n = len(new["u"])
    period = int(new["period"])
    if (
        (ppo is None and len(old["u"]) != n)
        or int(old["period"]) != period
        or not np.array_equal(old["states"][0], new["states"][0])
        or n % period
    ):
        raise ValueError("Need the same starting state, duration and repetition count")
    if failure_tick(cycles(m, new, goal), period) or not n:
        raise ValueError("Second recording must complete all requested cycles")
    stop = failure_tick(cycles(m, old, goal), period)
    if ppo is None and stop:
        raise ValueError("Compare only uninterrupted successful network rollouts")
    if ppo and ((stop is None and len(old["u"]) != n) or n != period * ppo["reps"]):
        raise ValueError("Incomplete paired PPO evaluation")
    # The level orthographic camera keeps two points at one height on one row.
    scene.elevation = 0
    scene.size = (382, 604)
    scene.scale = 295

    def center(name):
        return np.mean([d.body(name + "_" + s).xpos for s in "rl"], axis=0)

    def axes():
        hip = center("femur")
        shoulder = center("humerus")
        line = shoulder - hip
        return hip, shoulder, np.degrees(np.arctan2(line[:2], line[2]))

    d.qpos[:] = new["states"][0, : m.nq]
    mj.mj_fwdPosition(m, d)
    _, _, neutral = axes()

    def draw_run(page, pen, run, tick, x, color, title):
        state = run["states"][tick]
        d.qpos[:] = state[: m.nq]
        mj.mj_fwdPosition(m, d)
        hip, shoulder, angles = axes()
        h = (
            np.array(
                [
                    d.body("femur_" + s).xpos[2] - d.body("tibia_" + s).xpos[2]
                    for s in "rl"
                ]
            )
            * 1000
        )
        text(pen, x + 16, 120, title, 28, color, "lm")
        for j, (az, label) in enumerate(((0, "侧面"), (90, "正面"))):
            scene.origin = np.array([182.0, 564.0, 0.0])
            pic = scene.render(state[-m.nu :].clip(0, 1), d.subtree_com[1], az)
            g = ImageDraw.Draw(pic)
            a, b = scene.xy(hip), scene.xy(shoulder)
            g.line((a, b), fill=color, width=3)
            for p in [a, b]:
                g.ellipse((p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4), fill=color)
            if not j:
                for part in ("femur_r", "tibia_r"):
                    px, py = scene.xy(d.body(part).xpos)
                    g.line((px - 24, py, px + 24, py), fill=WHITE, width=2)
            page.paste(pic, (x + 382 * j, 148))
            text(pen, x + 185 + 382 * j, 148, label, 19, GREY, "mm")
        drop = run["metrics"][tick - 1, 2] if tick else 0.0
        third = (
            "肩髋连线变化  前倾 / 侧倾",
            f"{angles[0] - neutral[0]:+.1f}°  /  {angles[1] - neutral[1]:+.1f}°",
        )
        if ppo:
            foot = run["metrics"][:tick, 3].max(initial=0.0)
            third = ("足部最大水平位移  /  上限 30 mm", f"{foot:.2f} mm")
        for j, (name, value) in enumerate(
            (
                ("重心下降", f"{drop:.1f} mm"),
                ("髋相对膝高度  右 / 左", f"{h[0]:+.1f}  /  {h[1]:+.1f} mm"),
                third,
            )
        ):
            y = 787 + j * 53
            text(pen, x + 18, y, name, 23, GREY, "lm")
            text(pen, x + 740, y, value, 26, color if j == 0 else WHITE, "rm")

    bottom = int(np.argmax(new["metrics"][:, 2])) + 1
    for tick in [*range(0, n, 4), n]:
        img = Image.new("RGB", (1600, 1000), BG)
        g = ImageDraw.Draw(img)
        text(g, 40, 48, "MotionLab", 34, TEAL, "lm")
        text(
            g,
            266,
            48,
            f"{goal:g} mm 深蹲对照    /    第 {max(0, tick - 1) // period + 1} 次，共 {n // period} 次",
            29,
            WHITE,
            "lm",
        )
        text(
            g, 1560, 48, f"1×     {tick / 100:.2f}  /  {n / 100:.2f} s", 24, WHITE, "rm"
        )
        g.line((40, 85, 1560, 85), fill=GRID, width=3)
        g.line((40, 85, 40 + 1520 * tick / n, 85), fill=TEAL, width=3)
        g.line((800, 110, 800, 910), fill=GRID, width=2)
        frozen = stop and tick >= stop[0]
        old_title = "PPO 更新前" if ppo else "原网络"
        new_title = (
            f"PPO 更新后　/　{ppo['modes']} 维反馈"
            if ppo
            else "加入髋膝高度和上身姿态目标"
        )
        if frozen:
            old_title += f"　/　{stop[0] * 0.01:.2f} s {stop[1]}，定格"
        draw_run(
            img,
            g,
            old,
            stop[0] if frozen else tick,
            18,
            "#faab76" if frozen else BLUE,
            old_title,
        )
        draw_run(img, g, new, tick, 818, TEAL, new_title)
        g.line((40, 931, 1560, 931), fill=GRID, width=2)
        text(
            g,
            40,
            966,
            (
                f"相同肌肉兴奋误差　σ = {ppo['noise']:g}，序列 {ppo['seed']}　/　354 路肌肉　/　金点为重心　/　单个配对案例，整体效果以独立复验为准"
                if ppo
                else "两组均由神经网络驱动 354 路肌肉    /    金点为重心    /    高度差为负表示髋中心低于膝中心    /    倾角相对起步站姿"
            ),
            21,
            GREY,
            "lm",
        )
        if tick == 4 * round(bottom / 4):
            img.save(out / "comparison-bottom.png")
        if stop and stop[0] <= tick < stop[0] + 4:
            img.save(out / "first-failure.png")
        yield img
    img.save(out / "comparison-return.png")
    for _ in range(25):
        yield img


def paired_policy(m, path, web, goal, noise, seed, out):
    """Replay the very same noise array with a saved agent and its frozen body."""
    import torch

    from deep_evaluate import motor_noise
    from deep_feedback import simulate
    from deep_ppo import CorrectionPolicy
    from demonstrations import stand_state

    torch.set_num_threads(1)
    with np.load(web, allow_pickle=False) as data:
        x = stand_state(m, data)
    net, cfg = CorrectionPolicy.load(path)
    if (
        cfg["initial"] != hashlib.sha256(x.tobytes()).hexdigest()
        or goal != cfg["goal"]
        or noise <= 0
    ):
        raise ValueError("Expected matching body, depth and an execution-noise test")
    net.eval()
    reps = cfg.get("reps", 1)
    e = motor_noise(reps * cfg["period"], m.nu, noise, seed)
    info = {
        "noise": noise,
        "seed": seed,
        "modes": net.modes,
        "reps": reps,
        "checkpoint": hashlib.sha256(path.read_bytes()).hexdigest(),
        "error": hashlib.sha256(e.tobytes()).hexdigest(),
    }
    runs = []
    for name, policy in [("before", net.body), ("after", net.deterministic())]:
        trial = simulate(m, x, policy, cfg["block"], cfg["period"], error=e, reps=reps)
        np.savez_compressed(out / f"{name}.npz", **trial)
        info[name] = hashlib.sha256(trial["u"].tobytes()).hexdigest()
        runs.append(trial)
    (out / "pair.json").write_text(json.dumps(info, indent=2))
    return runs[0], runs[1], info


def render(
    path,
    out,
    goal=120,
    source="network",
    noise=0.0,
    compare=None,
    ppo_web=None,
    noise_seed=None,
):
    out.mkdir(exist_ok=True, parents=True)
    if (ppo_web is None) != (noise_seed is None):
        raise ValueError("A paired PPO replay needs both --ppo-web and --noise-seed")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        lib = Path(tmp) / "raster.so"
        subprocess.run(
            [
                "cc",
                "-O3",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("raster.c")),
                "-o",
                str(lib),
                "-lm",
            ],
            check=True,
        )
        scene = Scene(model(), ct.CDLL(str(lib)))
        if ppo_web:
            if compare or source != "network":
                raise ValueError(
                    "PPO replay uses the initial body in its own checkpoint"
                )
            old, run, info = paired_policy(
                scene.m, path, ppo_web, goal, noise, noise_seed, out
            )
            video(
                out / "comparison.mp4",
                paired_frames(scene, old, run, goal, out, ppo=info),
            )
            return
        with np.load(path, allow_pickle=False) as data:
            run = dict(data)
        if compare is not None:
            if source != "network" or noise:
                raise ValueError("Compare nominal network recordings only")
            with np.load(compare, allow_pickle=False) as f:
                old = dict(f)
            video(out / "comparison.mp4", paired_frames(scene, old, run, goal, out))
            return
        video(
            out / "squat.mp4", frames(scene, run, goal, out, source=source, noise=noise)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--goal", type=int, default=120)
    parser.add_argument(
        "--ppo-web",
        type=Path,
        help="Re-simulate a saved PPO checkpoint with this verified starting file",
    )
    parser.add_argument("--noise-seed", type=int)
    parser.add_argument(
        "--compare", type=Path, help="Earlier verified network recording"
    )
    parser.add_argument("--source", choices=("network", "search"), default="network")
    parser.add_argument(
        "--noise",
        type=float,
        default=0.0,
        help="Standard deviation used when recording the loaded trajectory",
    )
    render(**vars(parser.parse_args()))
