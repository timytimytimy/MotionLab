"""Summarize an existing paired search, using saved trajectories only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from kit_depth import mj, model, read, score


def export(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def foot_axes(trace, m):
    # Only forward kinematics for the original axes. No control or integration.
    d = mj.MjData(m)
    d.qpos[:] = trace["states"][0, : m.nq]
    mj.mj_kinematics(m, d)
    ids = [m.body(n + "_" + s).id for s in "rl" for n in ("calcn", "toes")]
    initial = 1000 * d.xpos[ids, :2].reshape(2, 2, 2)
    return initial + 1000 * trace["obs"][:, 8:16].reshape(-1, 2, 2, 2)


def angle(xy):
    axis = xy[..., 1, :] - xy[..., 0, :]
    return np.degrees(np.arctan2(axis[..., 1], axis[..., 0]))


def foot_event(trace, index, m):
    # Observations precede actions. At t = index / 100 this is the pose after
    # 'index' completed control intervals, not the one a frame earlier.
    shift = trace["obs"][index, 8:16].reshape(2, 2, 2) * 1000
    mag = np.linalg.norm(shift, axis=-1)
    side, point = np.unravel_index(mag.argmax(), mag.shape)
    if abs(mag.max() - trace["metrics"][index - 1, 3]) > 1e-6:
        raise ValueError("foot observation and reported displacement disagree")
    heel, toe = shift[side]
    yaw = angle(foot_axes(trace, m)[:, side])
    return {
        "time_s": index / 100,
        "initial_yaw_deg": float(yaw[0]),
        "event_yaw_deg": float(yaw[index]),
        "side": "RL"[side],
        "point": ("heel", "toe")[point],
        "displacement_mm": float(mag.max()),
        "midpoint_mm": float(np.linalg.norm((heel + toe) / 2)),
        "relative_to_midpoint_mm": float(np.linalg.norm((toe - heel) / 2)),
    }


def report(source, out):
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(source.glob("round*/results.json"))
    base = json.loads((source / "check.json").read_text())["rows"]
    trials, updates, failures = [], [], []
    m = model()
    for i, path in enumerate(paths, 1):
        doc = json.loads(path.read_text())
        for k, arm in doc["arms"].items():
            valid = []
            for j, r in enumerate(arm["candidates"]):
                pair = doc["pairs"][j // 2]
                trials.append(
                    {
                        "round": i,
                        "arm": k,
                        "candidate": r["name"],
                        "pair_error": pair["projection"],
                        **{
                            key: r.get(key)
                            for key in (
                                "steps",
                                "target_rms",
                                "calibrated_rms",
                                "executed_rms",
                                "recovered",
                                "depth_mm",
                                "valid_mm",
                                "foot_mm",
                                "horizontal_mm",
                                "posterior_at150",
                                "posterior_bottom",
                                "min_foot_N",
                                "return_speed_mm_s",
                                "end_mm",
                                "prefix",
                                "independent_excess_deg",
                                "coupled_excess_mm",
                                "coupled_excess_deg",
                            )
                        },
                        "first_event": "+".join(r.get("first_failure", [])),
                    }
                )
                if r["recovered"]:
                    valid.append(r["depth_mm"])
                if (
                    "foot" in r.get("first_failure", [])
                    and r["prefix"] + 1 < r["steps"]
                ):
                    trace = read(path.parent / (r["name"] + ".npz"))
                    failures.append(
                        {
                            "round": i,
                            "name": r["name"],
                            **foot_event(trace, r["prefix"] + 1, m),
                        }
                    )
            updates.append(
                {
                    "round": i,
                    "arm": k,
                    "steps": arm["steps"],
                    "recovered": len(valid),
                    "lowest_mm": min(valid, default=None),
                    "best_mm": max(valid, default=None),
                    "accepted": arm["accepted"],
                    "before_mm": arm["before_mm"],
                    "after_mm": arm["deep"]["depth_mm"]
                    if arm["accepted"]
                    else arm["before_mm"],
                    "proposed_mm": arm["deep"].get("depth_mm"),
                    "old_task_mm": arm["shallow"].get("depth_mm"),
                    "max_foot_mm": arm["deep"].get("foot_mm"),
                    "posterior_bottom": arm["deep"].get("posterior_bottom"),
                }
            )
    export(out / "trials.csv", trials)
    export(out / "updates.csv", updates)
    if failures:
        export(out / "foot-events.csv", failures)
    if not (paths[-1].parent / "test.json").exists():
        return
    tests = []
    for arm in ("base", "A", "B"):
        for goal in (160,) if arm == "base" else (160, 170, 180):
            run = read(
                source / "baseline.npz"
                if arm == "base"
                else paths[-1].parent / f"test_{arm}_{goal}.npz"
            )
            if "u" not in run:
                raise ValueError(f"invalid final run {arm} {goal}")
            for row, task in zip(score(run, 1e-6), score(run, goal), strict=True):
                tests.append(
                    {
                        "arm": arm,
                        "goal": goal,
                        "returned": row["passed"],
                        "in_band": task["passed"] and task["depth_mm"] <= goal + 5,
                        **{k: v for k, v in task.items() if k != "peak_angles"},
                        **dict(
                            zip(
                                (
                                    "hip_r",
                                    "knee_r",
                                    "ankle_r",
                                    "hip_l",
                                    "knee_l",
                                    "ankle_l",
                                ),
                                task["peak_angles"],
                                strict=True,
                            )
                        ),
                    }
                )
    export(out / "cycles.csv", tests)
    chart(base[0]["depth_mm"], updates, tests, out / "learning.png")
    if failures:
        # The first observed failure, in the recorded candidate order.
        case = failures[0]
        trace = read(paths[case["round"] - 1].parent / (case["name"] + ".npz"))
        side = "RL".index(case["side"])
        xy = foot_axes(trace, m)[:, side]
        foot_chart(xy, case, out / "foot.png")


def chart(start, updates, tests, path):
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from squat_view import FONT

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 12,
            "axes.unicode_minus": False,
        }
    )
    ink, muted, a, b = "#192F40", "#506577", "#007B71", "#B44525"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.45))
    fig.subplots_adjust(left=0.067, right=0.956, bottom=0.21, top=0.725, wspace=0.24)
    fig.text(0.042, 0.89, "徒手蹲起    /    肌肉策略更新与重载复验", size=20, color=ink)
    fig.text(
        0.043,
        0.81,
        "原版 354 路肌肉    ·    目标 180 mm    ·    单次训练",
        size=12,
        color=muted,
    )
    fig.text(0.59, 0.81, "━   A  调整前馈", color=a)
    fig.text(0.763, 0.81, "┄   B  调整前馈与反馈", color=b)
    for ax, title in [
        (left, "每轮更新后首蹲深度  /  mm"),
        (right, "重载后连续三蹲平均深度  /  mm"),
    ]:
        ax.set_title(title, loc="left", pad=10, color=ink, fontsize=13)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.grid(axis="y", color="#D7E2E7", lw=0.8)
        ax.set_axisbelow(True)
    for k, c, l, m in [("A", a, "-", "o"), ("B", b, "--", "s")]:
        rows = [r for r in updates if r["arm"] == k]
        y = [start] + [r["after_mm"] for r in rows]
        left.plot(
            y,
            color=c,
            ls=l,
            lw=2.5,
            marker=m,
            ms=9 if k == "A" else 5,
            mfc="white" if k == "A" else c,
        )
        left.text(len(y) - 0.87, y[-1], f"{y[-1]:.2f}", color=c, va="center", size=11)
        h = [
            np.mean([r["depth_mm"] for r in tests if r["arm"] == k and r["goal"] == g])
            for g in (160, 170, 180)
        ]
        x = np.arange(3) + (-0.135 if k == "A" else 0.135)
        right.bar(x, np.array(h) - 158, bottom=158, width=0.24, color=c)
        for xi, yi in zip(x, h, strict=True):
            right.text(xi, yi + 0.55, f"{yi:.2f}", size=10, ha="center", color=c)
    left.set(
        xticks=range(len(y)),
        xlim=(-0.1, len(y) - 0.15),
        ylim=(160, max(170, max(y) + 2)),
    )
    left.set_xlabel("更新轮次（0 为初始化）", color=muted, labelpad=8)
    for i, g in enumerate((160, 170, 180)):
        right.hlines(g, i - 0.36, i + 0.36, lw=1.6, ls="--", color=ink)
    right.set(
        xticks=[0, 1, 2], xticklabels=["160", "170（留出）", "180"], ylim=(158, 182)
    )
    right.set_xlabel("指令深度  /  mm", color=muted, labelpad=8)
    fig.text(
        0.045,
        0.04,
        "左图为确定性策略，两组前几轮几乎重合。右图虚线为每档目标。稳定回站与达到指定深度分别计分。",
        color=muted,
        fontsize=11,
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


def foot_chart(xy, case, path):
    from matplotlib import pyplot as plt

    ink, muted, a, b = "#192F40", "#506577", "#007B71", "#B44525"
    i = round(case["time_s"] * 100)
    side = "左" if case["side"] == "L" else "右"
    fig, (top, dist) = plt.subplots(
        1, 2, figsize=(11.7, 5.8), gridspec_kw={"width_ratios": [1, 1.55]}
    )
    fig.subplots_adjust(left=0.05, right=0.96, bottom=0.23, top=0.725, wspace=0.18)
    fig.text(
        0.05,
        0.899,
        "足部位移首次超标    /    " + side + "脚俯视与运动轨迹",
        size=20,
        color=ink,
    )
    fig.text(
        0.05,
        0.81,
        f"第 {case['round']} 轮    ·    探索候选 {case['name']}    ·    首次超标 {i / 100:.2f} s    ·    此候选未通过验收",
        color=muted,
    )
    xy = xy - xy[0].mean(0)
    for k, col in ((0, a), (i, b)):
        top.plot(-xy[k, :, 1], xy[k, :, 0], "-o", color=col, lw=3, ms=7)
        top.plot(*[-xy[k, :, 1].mean(), xy[k, :, 0].mean()], "o", ms=6, c=col)
    top.plot(-xy[: i + 1, 1, 1], xy[: i + 1, 1, 0], ":", lw=1.5, color=muted)
    top.axis("equal")
    top.set(xlim=(-105, 105), ylim=(-120, 120))
    top.set_aspect("equal", adjustable="box")
    top.axis("off")
    top.text(-35, 88, ha="right", s=f"起始 {angle(xy[0]):+.1f}°", color=a, va="center")
    top.text(22, 88, f"超标时 {angle(xy[i]):+.1f}°", color=b, va="center")
    top.text(36, -88, "跟骨", color=muted, va="center")
    top.text(-95, 52, "脚尖", color=muted)
    top.text(-95, -10, "两点中点", color=muted)
    top.set_title("跟骨到脚尖的连线，前方朝上", size=13, color=ink, pad=10)
    delta = xy - xy[0]
    for d, name, c in (
        (delta[:, 1], "脚尖", b),
        (delta[:, 0], "跟骨", "#31548d"),
        (delta.mean(axis=1), "中点", a),
    ):
        y = np.linalg.norm(d[: i + 1], axis=-1)
        dist.plot(np.arange(i + 1) / 100, y, c=c, lw=2.3)
        dist.scatter([i / 100], [y[-1]], color=c)
        dist.text(
            i / 100 + 0.05, y[-1], f"{name}  {y[-1]:.2f}", va="center", color=c, size=11
        )
    dist.axhline(30, xmax=0.78, ls="--", color=muted, zorder=-1)
    dist.set_title(
        "相对初始位置的水平位移  /  mm", loc="left", size=13, color=ink, pad=10
    )
    dist.spines[:].set_visible(False)
    dist.grid(axis="y", color="#dae2e8", lw=0.7)
    dist.tick_params(length=0, pad=6, colors=muted)
    dist.set(ylim=(0, 37), xlim=(0, i / 100 + 0.39))
    dist.set_xlabel("经过时间  /  秒", color=muted, labelpad=7)
    fig.text(
        0.05,
        0.047,
        "虚线为原有 30 mm 验收线。连线只表示跟骨和脚尖测点的方向。中点位移不能代替足底接触点的滑移。",
        size=11,
        color=muted,
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    report(**vars(parser.parse_args()))
