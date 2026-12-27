"""Paired noise-free validation for experiment 06. Run from model-train-new."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import metrics, save
from compare_tracking import GOALS, differences, movement_metrics, reference
from data import TRACK_NAMES, VALID_DEPTHS, track_ids
from environment import Batch
from learn import assess
from network import Agent, synergy
from physics import mj, model

NAMES = {
    "sign": "A 方向基线",
    "B": "B 加协同",
    "C": "C 加制动起身",
    "D": "D 加纠错课程",
    "persist": "连续噪声",
    "matched": "连续等量",
    "dynamic": "动态协同",
    "combined": "连续和动态",
    "joint": "D 联合探索",
}


def read_info(root, arm):
    info = json.loads((root / arm / "summary.json").read_text())
    if info["mujoco"] != mj.__version__:
        raise ValueError(f"MuJoCo mismatch at {root / arm}")
    return info


def mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return float(np.mean(values)) if values else None


def turn_rows(roots, arms):
    """By actual reset phase, never assign a new curriculum slot retroactively."""
    for root in roots:
        for arm in arms:
            lines = (root / arm / "train.jsonl").read_text().splitlines()
            points = [json.loads(line) for line in lines]
            log = points[-1]
            if "turn_audit" not in log:
                continue
            info = read_info(root, arm)
            if log["step"] != info["steps"]:
                raise ValueError("Missing final training record")
            for i, phase in enumerate(("stand", "descent", "near", "bottom", "ascent")):
                counts = {k: v[i] for k, v in log["turn_audit"].items()}
                pending = counts["turns"] - counts["early_end"] - counts["observed_200"]
                if pending < 0 or counts["continued_200"] > counts["observed_200"]:
                    raise ValueError("Inconsistent follow-up")
                yield dict(
                    arm=arm,
                    seed=info["seed"],
                    start=phase,
                    starts=log["starts"][i],
                    **counts,
                    pending=pending,
                )


def standing(out, m, raw, nets, seed):
    ids = track_ids(m)
    init = {k: raw[k] for k in ("stand", "activation")}
    for goal in GOALS:
        trial = {}
        for arm, net in nets.items():
            tag = f"{seed}_{arm}_{goal}"
            assess(net, m, init, goal, out, tag)
            with np.load(out / (tag + ".npz")) as saved:
                run = dict(saved)
            trial[arm] = metrics(run, goal), run["states"][:, ids]
        ref = reference(raw, goal)
        n = min(
            len(ref) - 1,
            *(round(stats["prefix_s"] * 100) for stats, _ in trial.values()),
        )
        for arm, (stats, q) in trial.items():
            yield {
                "arm": arm,
                "seed": seed,
                "goal_mm": goal,
                "held_out": goal in VALID_DEPTHS,
                "matched_frames": n,
                **stats,
                **differences(q, ref, n),
                **movement_metrics(q, ref, n),
            }


def bottoms(m, raw, nets, seed):
    """As in compare_tracking.bottom_check, with separate knee/whole-leg tests."""
    ids = track_ids(m)[:4]
    rows = np.flatnonzero(raw["reset"][:, 1] == 3)
    if len(rows) != 15:
        raise ValueError("Expected 15 bottom poses")
    for arm, net in nets.items():
        env = Batch(m, raw, seed, initial_rows=rows)
        q0 = env.current["q"][:, ids].copy()
        d0 = env.current["depth"].copy()
        live = np.ones(len(rows), dtype=bool)
        for k in range(1, 21):
            _, done, *_ = env.step(net(env.obs())[0].clip(0, 1).numpy())
            live &= ~done
            if k not in (10, 20):
                continue
            ext = np.rad2deg(q0 - env.current["q"][:, ids])
            rise = d0 - env.current["depth"]
            for i, row in enumerate(rows):
                clip = raw["reset_ref"][row, 0]
                goal, duration, _ = raw["train_clips"][clip]
                up = live[i] and rise[i] > 0 and (ext[i, 2:] > 0).all()
                yield {
                    "arm": arm,
                    "seed": seed,
                    "goal_mm": goal,
                    "duration": duration,
                    "ms": 10 * k,
                    "valid": bool(live[i]),
                    "rise_mm": float(rise[i]) if live[i] else None,
                    "knee_extension_deg": float(ext[i, 2:].mean()) if live[i] else None,
                    "hip_extension_deg": float(ext[i, :2].mean()) if live[i] else None,
                    "knees_up": bool(up),
                    "hips_knees_up": bool(up and (ext[i, :2] > 0).all()),
                }


def summarize(standing_rows, bottom_rows, arms):
    for arm in arms:
        trials = [r for r in standing_rows if r["arm"] == arm]
        row = {"arm": arm}
        for prefix, subset in [
            ("", trials),
            ("held_", [r for r in trials if r["held_out"]]),
        ]:
            row.update(
                {
                    prefix + "n": len(subset),
                    prefix + "complete": sum(r["complete"] > 0 for r in subset),
                    prefix + "stable_return": sum(
                        r["stable_return"] > 0 for r in subset
                    ),
                    prefix + "three_pass": sum(r["three_pass"] for r in subset),
                    prefix + "matched_500ms": sum(
                        r["matched_frames"] >= 50 for r in subset
                    ),
                }
            )
            for key in (
                "prefix_s",
                "hit10",
                "hit50",
                "useful50",
                "hip_hit50",
                "knee_hit50",
                "first_500ms_deg",
                "mean_deg",
                "hip_travel_deg",
                "max_rise_after_peak_mm",
            ):
                row[prefix + key] = mean(subset, key)
        for ms in (100, 200):
            subset = [r for r in bottom_rows if r["arm"] == arm and r["ms"] == ms]
            prefix = f"bottom_{ms}_"
            row[prefix + "n"] = len(subset)
            for key in ("valid", "knees_up", "hips_knees_up"):
                row[prefix + key] = sum(r[key] for r in subset)
            for key in ("rise_mm", "knee_extension_deg", "hip_extension_deg"):
                row[prefix + key] = mean(subset, key)
        yield row


@torch.no_grad()
def compare(out, roots, arms):
    if len(set(arms)) != len(arms):
        raise ValueError("Duplicate arm")
    out.mkdir(parents=True, exist_ok=True)
    info = [[read_info(path, arm) for arm in arms] for path in roots]
    budgets = {(i["steps"], i["updates"]) for run in info for i in run}
    if (
        len(budgets) != 1
        or any(len({i["seed"] for i in run}) != 1 for run in info)
        or len({run[0]["seed"] for run in info}) != len(roots)
    ):
        raise ValueError("Unpaired budget, mismatched or duplicate seed")
    m = model()
    trials, locals_, curves = [], [], []
    for root, run in zip(roots, info, strict=True):
        seed = run[0]["seed"]
        raw = dict(np.load(root / "web.npz"))
        if tuple(raw["track_names"]) != TRACK_NAMES:
            raise ValueError("Web joint order mismatch")
        nets = {}
        q = synergy(m, raw["stand"])
        for arm, data in zip(arms, run, strict=True):
            net = Agent(q.clone())
            net.load_state_dict(
                torch.load(
                    root / arm / "final.pt", map_location="cpu", weights_only=True
                )
            )
            nets[arm] = net.eval()
            for point in data.get("evals", []):
                if point["goal"] == 160:
                    curves.append(
                        {
                            "seed": seed,
                            "arm": arm,
                            "step": point["step"],
                            "prefix_s": point["prefix"] / 100,
                            "complete": point["reached"],
                        }
                    )
        trials.extend(standing(out, m, raw, nets, seed))
        locals_.extend(bottoms(m, raw, nets, seed))
    summary = list(summarize(trials, locals_, arms))
    for name, rows in [
        ("standing", trials),
        ("bottom", locals_),
        ("summary", summary),
        ("curves", curves),
        ("turns", list(turn_rows(roots, arms))),
    ]:
        if rows:
            save(out / (name + ".csv"), rows)
    return summary, curves, len(roots), next(iter(budgets))[0]


def braking_plot(out, plt, ink, muted, teal, line):
    """Align the valid prefixes at their first goal crossing. No post-failure frames."""
    import csv

    with (out / "standing.csv").open() as f:
        runs = list(csv.DictReader(f))
    stats, traces = [], []
    for row in runs:
        n = round(float(row["prefix_s"]) * 100)
        tag = "{seed}_{arm}_{goal_mm}.npz".format(**row)
        with np.load(out / tag) as saved:
            drop = saved["metrics"][:n, 2]
        offset = drop - float(row["goal_mm"])
        hits = np.flatnonzero(offset >= 0)
        if not len(hits):
            continue
        i = hits[0]
        t = (np.arange(n) - i) * 10
        down = 100 * np.diff(drop, prepend=0.0)
        stats.append(
            {
                "arm": row["arm"],
                "seed": row["seed"],
                "goal_mm": row["goal_mm"],
                "entry_ms": (i + 1) * 10,
                "valid_after_ms": t[-1],
                "entry_down_mm_s": down[i],
                "last_down_mm_s": down[-1],
                "last_offset_mm": offset[-1],
                "event": row["event"],
            }
        )
        traces.append((t, offset, down))
    if not traces:
        return
    save(out / "braking.csv", stats)
    end = max(200, 50 * np.ceil(max(t[-1] for t, _, _ in traces) / 50))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    fig.subplots_adjust(left=0.081, right=0.962, top=0.695, bottom=0.235, wspace=0.25)
    fig.text(
        0.055,
        0.882,
        "达到目标深度后，身体往哪儿走？",
        fontsize=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.055,
        0.799,
        f"从站立出发 {len(runs)} 次，其中 {len(stats)} 次在失稳前达到目标深度。每条线代表一次尝试，橙点是最后一个合格时刻。",
        color=muted,
        fontsize=12,
    )
    for ax, label, j in zip(axes, ["超过目标的深度（mm）", "下降速度（mm/s）"], [1, 2]):
        ax.set_title(label, loc="left", fontsize=13, color=ink, pad=13)
        ax.grid(axis="y", color=line)
        ax.axvline(0, color=muted, ls="--", lw=1)
        ax.axhline(0, color=ink, lw=1)
        for seq in traces:
            x, y = seq[0], seq[j]
            ax.plot(x, y, color=teal, lw=1.35, alpha=0.48)
            ax.scatter(x[-1], y[-1], s=19, color="#D8652B", alpha=0.83, zorder=4)
        ax.set_xlim(-200, end + 10)
        ax.set_xticks(np.arange(-200, end + 1, 100))
        ax.set_xlabel("相对首次达标深度的时间（ms）", color=muted, labelpad=9)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.spines[:].set_visible(False)

    def med(k):
        return np.median([s[k] for s in stats])

    count = sum(s["last_down_mm_s"] > 0 for s in stats)
    fig.text(
        0.055,
        0.083,
        f"下降速度中位数从 {med('entry_down_mm_s'):.0f} mm/s 变到 {med('last_down_mm_s'):.0f} mm/s。最后一个合格时刻仍在下降的有 {count}/{len(stats)} 次。",
        color=ink,
        fontsize=12,
    )
    fig.text(
        0.055,
        0.025,
        "以重心下降为正，按过去 10 ms 的位移估算速度。各次末帧时间不同，未拼接或延长失稳后的轨迹。",
        fontsize=10,
        color=muted,
    )
    fig.savefig(out / "braking.png", dpi=150)
    plt.close(fig)


def chart(out, summary, curves, seeds, budget):
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    from graphics import FONT

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
        }
    )
    ink = "#163348"
    muted = "#516C82"
    teal = "#007A73"
    line = "#DAE4EB"
    braking_plot(out, plt, ink, muted, teal, line)
    count = len(summary)
    width = max(13, count * 1.8)
    height = 6.4 + 0.39 * count
    fig = plt.figure(figsize=(width, height))
    fig.text(
        0.046,
        0.933,
        "徒手深蹲   /   站立出发与底部反向",
        fontsize=21,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.954,
        0.942,
        f"每组 {seeds} 个种子   ·   每个种子 {budget:,} 步   ·   无探索噪声复验",
        ha="right",
        fontsize=12,
        color=muted,
    )
    fig.text(
        0.046, 0.865, "160 mm 目标下首次失稳前的时长（秒）", fontsize=14, color=ink
    )
    fig.text(
        0.954,
        0.868,
        "横轴为训练步数（千步）   ·   细线为各个种子，粗线为均值",
        ha="right",
        color=muted,
    )
    y0 = 0.865 - 2.48 / height
    panels = fig.add_gridspec(
        1, count, left=0.069, right=0.952, top=0.798, bottom=y0, wspace=0.20
    )
    vals = [r["prefix_s"] for r in curves]
    bottom = max(0, min(vals, default=0) - 0.04)
    top = max(max(vals, default=1) + 0.04, bottom + 0.14)
    for col, row in enumerate(summary):
        ax = fig.add_subplot(panels[0, col])
        arm = row["arm"]
        color = "#996131" if arm == "sign" else teal
        obs = [r for r in curves if r["arm"] == arm]
        xs = sorted({r["step"] for r in obs})
        ys = []
        for seed in sorted({r["seed"] for r in obs}):
            linepts = {r["step"]: r["prefix_s"] for r in obs if r["seed"] == seed}
            ys.append([linepts.get(step, np.nan) for step in xs])
        x = np.array(xs) / 1000
        if ys:
            for y in ys:
                ax.plot(x, y, color=muted, alpha=0.32, lw=1.4, marker=".", markersize=4)
            ax.plot(
                x, np.mean(ys, axis=0), color=color, marker="o", lw=2.7, markersize=4
            )
            ax.set_xticks(np.unique([x[0], x[-1]]))
            ax.margins(x=0.13)
        else:
            ax.text(
                0.5, 0.5, "无中间复验", transform=ax.transAxes, ha="center", color=muted
            )
            ax.set_xticks([])
        ax.set_title(
            NAMES.get(arm, arm), color=color, pad=6, fontsize=12, weight="bold"
        )
        ax.set_ylim(bottom, top)
        ax.set_yticks(np.linspace(bottom, top, 4))
        ax.yaxis.set_major_formatter("{x:.2f}")
        ax.tick_params(
            length=0, labelleft=(col == 0), colors=muted, pad=5, labelsize=10
        )
        ax.grid(axis="y", color=line)
        ax.spines[:].set_visible(False)
    ty = y0 - 0.82 / height
    fig.text(
        0.046,
        ty,
        "最终权重   /   从站立出发的四档口令与从底部出发的 200 ms 局部测试",
        fontsize=14,
        color=ink,
    )
    axis = fig.add_axes([0.045, 0.135, 0.91, ty - 0.155])
    axis.set_axis_off()
    headers = [
        "组别",
        "站立完成",
        "留出完成",
        "关节同向率",
        "底部有效",
        "重心上升 mm",
        "伸膝 °",
        "伸双膝并上升",
        "伸双髋双膝并上升",
    ]

    def value(x, fmt):
        return format(x, fmt) if x is not None else "—"

    data = []
    for r in summary:
        d = r["bottom_200_n"]
        data.append(
            [
                NAMES.get(r["arm"], r["arm"]),
                f"{r['complete']}/{r['n']}",
                f"{r['held_complete']}/{r['held_n']}",
                value(r["hit50"], ".1%"),
                f"{r['bottom_200_valid']}/{d}",
                value(r["bottom_200_rise_mm"], "+.2f"),
                value(r["bottom_200_knee_extension_deg"], "+.2f"),
                f"{r['bottom_200_knees_up']}/{d}",
                f"{r['bottom_200_hips_knees_up']}/{d}",
            ]
        )
    table = axis.table(
        cellText=data,
        colLabels=headers,
        colWidths=[0.12, 0.09, 0.09, 0.108, 0.098, 0.125, 0.089, 0.12, 0.16],
        cellLoc="center",
        bbox=(0, 0, 1, 1),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (i, j), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.get_text().set_color(ink if i else "white")
        cell.set_facecolor(
            (
                ("#F1F5F8" if i % 2 else "#FAFCFD")
                if j < 4
                else ("#E7F5F2" if i % 2 else "#F4FAF9")
            )
            if i
            else (ink if j < 4 else teal)
        )
    fig.text(
        0.046,
        0.078,
        "站立目标为 60、80、160、180 mm，留出 80、180 mm。同向率取前 0.50 秒，按 50 ms 净变化计算，仅统计可配对时间窗。",
        color=muted,
        fontsize=10.5,
    )
    fig.text(
        0.046,
        0.038,
        "底部测试每种子 15 个起点，正值表示上升或伸展。位移和角度取有效均值，成功数以全部尝试为分母。局部反向不计完整回站。",
        color=muted,
        fontsize=10.5,
    )
    fig.savefig(out / "comparison.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--replay", nargs=3, help="Three arms at first seed, 160 mm")
    args = parser.parse_args()
    if args.replay and not set(args.replay) <= set(args.arms):
        parser.error("Replay groups must also be in --arms")
    torch.set_num_threads(1)
    report = compare(args.out, args.roots, args.arms)
    chart(args.out, *report)

    if args.replay:
        from report import Attempt, replay

        seed = read_info(args.roots[0], args.arms[0])["seed"]
        attempts = [
            Attempt(args.out / f"{seed}_{arm}_160.npz", 160) for arm in args.replay
        ]
        replay(attempts, args.out, [NAMES.get(a, a) for a in args.replay])
