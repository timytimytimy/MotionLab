"""Experiments 07 and 08. Evaluate final policies without noise or reference."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.evaluation.validation import score
from motionlab.experiments.studies._shared.graphics import FONT
from motionlab.experiments.studies._shared.replay import Attempt, replay
from motionlab.experiments.studies._shared.tracking import compare, read_info, save

NAMES = {
    "A": "A 原奖励",
    "B": "B 提前制动",
    "C": "C 分叉与模仿",
    "D": "D 制动、分叉与模仿",
}
DEPTH_NAMES = {"base": "继续 PPO", "first": "起步分叉", "layer": "分层分叉"}


def analyze(depth, knees, goal):
    """First cycle, valid prefix only. Input omits the zero-depth reset."""
    z = np.r_[0.0, depth]
    hits = np.flatnonzero(z >= goal)
    t = int(hits[0]) if hits.size else None
    result = {
        "reached": int(t is not None),
        "entry_ms": None,
        "entry_down_mm_s": None,
        "before_mm_s": None,
        "approach_mm_s": None,
        "slowing_mm_s": None,
        "braked": 0,
        "turn_ms": None,
        "turned": 0,
        "observed_200": 0,
        "continued_200": 0,
    }
    if t:
        result.update(entry_ms=t * 10, entry_down_mm_s=(z[t] - z[t - 1]) * 100)
        if t >= 10:
            before = (z[t - 5] - z[t - 10]) * 20
            approach = (z[t] - z[t - 5]) * 20
            result.update(
                before_mm_s=before,
                approach_mm_s=approach,
                slowing_mm_s=before - approach,
                braked=int(before > approach > 0),
            )
    # Match the coach's capped records. A bounce below target earns no credit.
    # The independent replay estimates vertical direction from the past 10 ms.
    peak = np.minimum(np.maximum.accumulate(z), goal)
    rise = (peak - np.maximum(z, 0)) / goal
    fresh = np.diff(np.maximum.accumulate(rise)) > 0
    extending = np.r_[False, (np.diff(knees, axis=0) < 0).all(1)]
    turn = np.flatnonzero(
        fresh
        & (peak[1:] >= 0.85 * goal)
        & (rise[1:] >= 0.03)
        & (np.diff(z) < 0)
        & extending[: len(depth)]
    )
    if turn.size:
        i = int(turn[0])
        result.update(turned=1, turn_ms=(i + 1) * 10)
        if i + 20 < len(depth):
            result.update(
                observed_200=1,
                continued_200=int(
                    depth[i + 20] < depth[i] and (knees[i + 20] < knees[i]).all()
                ),
            )
    return result


def audit(out, summary):
    """Keep unsuccessful and interrupted attempts in the denominator."""
    with (out / "standing.csv").open() as f:
        trials = list(csv.DictReader(f))
    rows = []
    for trial in trials:
        path = out / "{seed}_{arm}_{goal_mm}.npz".format(**trial)
        goal = int(trial["goal_mm"])
        valid = round(float(trial["prefix_s"]) * 100)
        with np.load(path) as saved:
            run = dict(saved)
        period = int(run["period"])
        n = min(valid, period)
        reps = sum(row["passed"] for row in score(run, goal)[: valid // period])
        rows.append(
            dict(
                arm=trial["arm"],
                seed=int(trial["seed"]),
                goal_mm=goal,
                prefix_s=float(trial["prefix_s"]),
                event=trial["event"],
                **analyze(run["metrics"][:n, 2], run["joints"][:n, 1::3], goal),
                valid_reps=reps,
                finished=int(reps > 0),
            )
        )
    with (out / "turns.csv").open() as f:
        counts = list(csv.DictReader(f))
    for item in summary:
        sub = [r for r in rows if r["arm"] == item["arm"]]
        starts = [
            r for r in counts if r["arm"] == item["arm"] and r["start"] == "stand"
        ]
        if {r["seed"] for r in sub} != {int(r["seed"]) for r in starts}:
            raise ValueError(f"Incomplete standing turn audit for {item['arm']}")
        for field in ("starts", "turns", "continued_200"):
            item["train_stand_" + field] = sum(int(r[field]) for r in starts)
        for field in (
            "reached",
            "braked",
            "turned",
            "observed_200",
            "continued_200",
            "valid_reps",
            "finished",
        ):
            item[field] = sum(r[field] for r in sub)
        item["speed_pairs"] = sum(r["before_mm_s"] is not None for r in sub)
        for field in (
            "before_mm_s",
            "approach_mm_s",
            "entry_down_mm_s",
            "slowing_mm_s",
        ):
            values = [r[field] for r in sub if r[field] is not None]
            item["median_" + field] = np.median(values) if values else None
    save(out / "braking.csv", rows)
    save(out / "summary.csv", summary)
    return rows


def chart(out, summary, curves, seeds, budget, rows, *, depth=False):
    """Raw validation curves and paired changes before the first depth crossing."""
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    ink, muted, teal, warm = "#193344", "#526E82", "#00776D", "#B14F22"
    names = DEPTH_NAMES if depth else NAMES
    fig, axes = plt.subplots(2, len(names), figsize=(14, 10), sharey="row")
    fig.subplots_adjust(
        left=0.076, right=0.946, top=0.816, bottom=0.427, wspace=0.23, hspace=0.98
    )

    def title(y, label, note, main=False):
        fig.text(0.047, y, label, fontsize=21 if main else 14, color=ink, weight="bold")
        fig.text(0.95, y, note, ha="right", color=muted)

    title(
        0.937,
        "徒手深蹲    /    起步分叉与分层分叉"
        if depth
        else "徒手深蹲    /    提前制动与分叉采样",
        f"每组 {seeds} 个种子   ·   每种子 {budget:,} 个物理控制步   ·   无噪声复验",
        True,
    )
    title(
        0.875,
        "目标 160 mm 时首次失稳前的时长（秒）",
        "横轴为累计采样千步，含分叉   ·   灰线为各个种子，粗线为均值",
    )
    title(
        0.617,
        "达到目标深度前的平均下降速度（mm/s）",
        "每条线对应一次到达，向下表示减速   ·   左右分别为前后两个 50 ms 窗口",
    )
    title(
        0.352,
        "从站立出发的最终策略复验",
        "每个种子各试 60、80、160、180 mm   ·   只统计首次失稳前的动作",
    )
    for i, r in enumerate(summary):
        arm = r["arm"]
        ax, paired = axes[:, i]
        ax.set_title(names[arm], pad=8, color=ink, fontsize=12)
        obs = [p for p in curves if p["arm"] == arm]
        lines = []
        x = None
        for seed in sorted({p["seed"] for p in obs}):
            points = [p for p in obs if p["seed"] == seed]
            steps = np.array([p["step"] for p in points]) / 1000
            if lines and not np.array_equal(x, steps):
                raise ValueError(f"Unpaired checkpoint steps in {arm}")
            x = steps
            y = np.array([p["prefix_s"] for p in points])
            lines.append(y)
            ax.plot(x, y, color=muted, lw=1.3, alpha=0.40, marker=".")
        if lines:
            ax.plot(x, np.mean(lines, axis=0), marker="o", ms=5, color=teal, lw=2.5)
            ax.set_xticks(x if len(x) <= 4 else x[[0, (len(x) - 1) // 2, -1]])
        else:
            ax.set_xticks([])
            ax.text(
                0.5, 0.5, "无中间复验", ha="center", transform=ax.transAxes, color=muted
            )
        for p in rows:
            if p["arm"] == arm and p["before_mm_s"] is not None:
                paired.plot(
                    [0, 1],
                    [p["before_mm_s"], p["approach_mm_s"]],
                    marker="o",
                    ms=4,
                    color=teal if p["braked"] else warm,
                    alpha=0.80,
                )
        if not r["speed_pairs"]:
            paired.text(
                0.5,
                0.5,
                "无可配对到达记录",
                ha="center",
                transform=paired.transAxes,
                color=muted,
            )
        paired.set_xticks([0, 1], ["前 100–50 ms", "前 50–0 ms"])
        paired.set_xlim(-0.32, 1.32)
        for a in (ax, paired):
            a.spines[:].set_visible(False)
            a.tick_params(length=0, colors=muted, labelsize=10, pad=6)
            a.grid(axis="y", color="#DFE9EF")
            a.yaxis.set_major_locator(MaxNLocator(4))
    headers = [
        "组别",
        "达到目标",
        "减速 / 可配对",
        "到达速度 mm/s",
        "有效反向",
        "200 ms 后改善",
        "完成蹲起",
        "合格总次数",
    ]
    data = []
    for r in summary:

        def counts(k, r=r):
            return f"{r[k]}/{r['n']}"

        v = r["median_entry_down_mm_s"]
        data.append(
            [
                names[r["arm"]],
                counts("reached"),
                f"{r['braked']}/{r['speed_pairs']}" if r["speed_pairs"] else "—",
                f"{v:.0f}" if v is not None else "—",
                counts("turned"),
                counts("continued_200"),
                counts("finished"),
                r["valid_reps"],
            ]
        )
    axis = fig.add_axes([0.045, 0.146, 0.91, 0.176])
    axis.set_axis_off()
    table = axis.table(
        cellText=data,
        colLabels=headers,
        colWidths=[0.20, 0.1, 0.12, 0.135, 0.1, 0.12, 0.11, 0.115],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.get_text().set_color(ink if i else "white")
        cell.set_facecolor(
            (ink if j < 4 else teal) if not i else ("#F0F6F8" if i % 2 else "#FAFCFC")
        )
    for y, note in (
        (
            0.103,
            "到达速度取首次达到目标深度前 10 ms 的下降速度中位数。减速要求后 50 ms 的下降速度小于前 50 ms，且两段均向下。",
        ),
        (
            0.069,
            "有效反向要求下降至少达到目标的 85%，扣除超深后回升至少 3%，且双膝同时伸展。改善表示 200 ms 后重心更高、双膝进一步伸展。",
        ),
        (
            0.035,
            "到达与反向只检查首周期。完成蹲起要求达到目标、稳定回站并保持 0.5 秒，按成功试次计。合格总次数累计每次尝试中最多三次完整蹲起。",
        ),
    ):
        fig.text(0.047, y, note, color=muted, fontsize=10.5)
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)


def audit_budgets(out, roots, *, depth=False):
    """Check all simulation costs, including masked tails and post-update reruns."""
    totals, details, coverage = [], [], []
    for root in roots:
        for arm in DEPTH_NAMES if depth else NAMES:
            info = read_info(root, arm)
            with (root / arm / "train.jsonl").open() as f:
                logs = [json.loads(line) for line in f]
            approach = expected = 0
            on_policy = 0
            reward = 0.0
            count = 0
            for step, row in enumerate(logs, 1):
                b = row.get("branch", {})
                if bool(b) != (arm in ("C", "D", "first", "layer")):
                    raise ValueError("Wrong exploration arm")
                if depth and b and (step - 1) % 5 == 0:
                    approach += 500
                    sources = set()
                    for state in b["crossings"]:
                        if state["usable"]:
                            sources.add((state["level"], state["goal"], state["ms"]))
                        coverage.append(
                            {"arm": arm, "seed": info["seed"], "update": step, **state}
                        )
                if b.get("forked"):
                    if (
                        depth
                        and (b["level"], b["start"]["goal"], 10 * b["start"]["age"])
                        not in sources
                    ):
                        raise ValueError("No matching live crossing")
                    trials = b["trials"]
                    if len(trials) != 9:
                        raise ValueError("Incomplete search")
                    count += 1
                    k = b["selected"]
                    if k is not None and not (
                        k > 0 and trials[k]["brake"] and trials[k]["valid_steps"] == 32
                    ):
                        raise ValueError("Invalid demonstration")
                    for j, r in enumerate([*trials, b["post"]]):
                        details.append(
                            {
                                "arm": arm,
                                "seed": info["seed"],
                                "update": step,
                                "goal_mm": b["start"]["goal"],
                                "age": b["start"]["age"],
                                "depth_mm": b["initial_depth"],
                                "down_mm_s": b["initial_down"],
                                "trial": j,
                                "selected": int(k == j),
                                **(
                                    {
                                        "requested": b["requested"],
                                        "level": b["level"],
                                        "block_age": b["block_age"],
                                        "peak_mm": r.get("peak_mm"),
                                    }
                                    if depth
                                    else {}
                                ),
                                **r,
                            }
                        )
                    expected += 32 * (len(trials) + 1)
                current = row.get("on_policy_steps", row["step"])
                if (
                    current + expected + approach != row["step"]
                    or row.get("approach_steps", 0) != approach
                    or row["step"]
                    != 1280 * step + ((-step % 5) * 100 if approach else 0)
                    or row.get("branch_steps", 0) != expected
                ):
                    raise ValueError("Unbalanced physical budget")
                reward += (current - on_policy) * row["terms"]["deceleration"]
                on_policy = current
            if (
                len(logs) != info["updates"]
                or on_policy + expected + approach != info["steps"]
            ):
                raise ValueError("Incomplete training budget")
            totals.append(
                {
                    "arm": arm,
                    "seed": info["seed"],
                    "on_policy": on_policy,
                    "branch": expected,
                    **({"approach": approach} if depth else {}),
                    "total": on_policy + expected + approach,
                    "forks": count,
                    "accepted": sum(
                        r.get("branch", {}).get("selected") is not None for r in logs
                    ),
                    "updates_with_bc": sum(r.get("bc_loss", 0) > 0 for r in logs),
                    "decel_reward_per_1000": reward * 1000 / on_policy,
                    "train_ms": round(info["seconds"] * 1000),
                }
            )
    save(out / "budget.csv", totals)
    if coverage:
        save(out / "crossings.csv", coverage)
        levels = []
        for mode, level in [("first", 8)] + [
            ("layer", l) for l in (20, 40, 60, 80, 100)
        ]:
            entry = [r for r in coverage if r["arm"] == mode and r["level"] == level]
            trials = [r for r in details if r["arm"] == mode and r["level"] == level]
            draws = [r for r in trials if 1 <= r["trial"] <= 8]
            levels.append(
                {
                    "arm": mode,
                    "level": level,
                    "crossings": len(entry),
                    "eligible": sum(r["usable"] for r in entry),
                    "searches": len(draws) // 8,
                    "proposals": len(draws),
                    **{
                        f"valid_{h * 10}": sum(r["valid_steps"] >= h for r in draws)
                        for h in (8, 16, 32)
                    },
                    "brakes": sum(r["brake"] for r in draws),
                    "turns": sum(r["turn"] for r in draws),
                    "accepted": sum(r["selected"] for r in draws),
                    "baseline_brakes": sum(
                        r["brake"] for r in trials if r["trial"] == 0
                    ),
                    "post_brakes": sum(r["brake"] for r in trials if r["trial"] == 9),
                }
            )
        save(out / "levels.csv", levels)
    if details:
        save(out / "forks.csv", details)


def main(out, roots, depth=False):
    torch.set_num_threads(1)
    names = DEPTH_NAMES if depth else NAMES
    field = "depth" if depth else "factorial"
    for root in roots:
        for arm in names:
            info = read_info(root, arm)
            if info.get(field) != arm:
                raise ValueError(f"Unexpected {field} arm in {root / arm}")
    summary, curves, seeds, budget = compare(out, roots, list(names))
    audit_budgets(out, roots, depth=depth)
    rows = audit(out, summary)
    chart(out, summary, curves, seeds, budget, rows, depth=depth)
    arms = list(names) if depth else list("ABD")
    replay(
        [Attempt(out / f"7_{arm}_160.npz", 160) for arm in arms],
        out,
        list(names.values()) if depth else [NAMES["A"], NAMES["B"], "D 制动和分叉"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument(
        "--depth", action="store_true", help="Experiment 08: base / first / layer"
    )
    main(**vars(p.parse_args()))
