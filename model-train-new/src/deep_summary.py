"""Repeated muscle control and same-budget PPO reports from frozen evaluations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from deep_audit import cycles, write_csv
from deep_report import setup, table
from physics import mj, model

PALETTE = ("#51657f", "#007b70", "#ba542d", "#6656ae", "#1d6db3")
GROUPS = ("episode-scalar", "episode-vector", "window-scalar", "window-vector")
NAMES = ("原网络", "整蹲 · 1 维", "整蹲 · 31 维", "160 ms · 1 维", "160 ms · 31 维")


def complete(rows):
    """Count full episodes even when some trials end before the requested rep."""
    grouped = defaultdict(list)
    for row in rows:
        key = (
            row["network"],
            row["precision"],
            float(row["motor_noise"]),
            int(row["noise_seed"]),
        )
        grouped[key].append(row)
    results = []
    for (_, _, level, seed), batch in grouped.items():
        request = int(batch[0].get("requested", 1))
        ids = [int(row.get("rep", 1)) for row in batch]
        if (
            request < 1
            or ids != list(range(1, len(batch) + 1))
            or len(ids) > request
            or any(int(row.get("requested", 1)) != request for row in batch)
        ):
            raise ValueError("Not a single ordered verification episode")
        ok = len(batch) == request and all(int(row["pass"]) for row in batch)
        results.append(
            {
                "group": batch[0]["group"],
                "sigma": level,
                "seed": seed,
                "passed": int(ok),
                "requested": request,
            }
        )
    return results


def layout(title, subtitle, footnote, panels):
    import matplotlib.pyplot as plt

    setup()
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.2))
    fig.subplots_adjust(
        left=0.076, right=0.96, top=0.813, bottom=0.134, hspace=0.50, wspace=0.245
    )
    fig.text(0.051, 0.94, title, fontsize=21, weight="bold")
    fig.text(0.051, 0.883, subtitle, fontsize=12)
    fig.text(0.051, 0.043, footnote, fontsize=11, color="#415468")
    for ax, panel in zip(axes.flat, panels, strict=True):
        ax.set_title(panel, loc="left", pad=12, fontsize=14)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e0e9ef", lw=0.8)
    return fig, axes.flat


def posture(m, run, audits, *, diagnose=False):
    """Decompose actual COM descent about the hip at each verified bottom.

    A signed mass-weighted contribution is a kinematic identity. It cannot
    identify the cause of an individual joint motion or muscle activation.
    """
    groups = np.zeros(m.nbody, dtype=int)
    for i in range(1, m.nbody):
        groups[i] = groups[m.body_parentid[i]]
        for k, name in enumerate(["clavicle", "femur", "tibia"], 1):
            if m.body(i).name in (name + "_r", name + "_l"):
                groups[i] = k
    mass = m.body_mass / m.body_mass.sum()
    d = mj.MjData(m)

    def midpoint(name):
        return np.mean([d.body(name + "_" + s).xpos for s in "rl"], axis=0)

    def measure(i):
        d.qpos[:] = run["states"][i, : m.nq]
        mj.mj_fwdPosition(m, d)
        hip = midpoint("femur")
        axis = midpoint("humerus") - hip
        foot = (midpoint("calcn") + midpoint("toes")) / 2
        relative = np.bincount(
            groups, weights=mass * (d.xipos[:, 2] - hip[2]) * 1000, minlength=4
        )
        return {
            "hip_z_mm": hip[2] * 1000,
            "knee_z_mm": midpoint("tibia")[2] * 1000,
            "shoulder_z_mm": midpoint("humerus")[2] * 1000,
            "wrist_z_mm": midpoint("lunate")[2] * 1000,
            "trunk_lean_deg": np.degrees(np.arctan2(axis[0], axis[2])),
            "trunk_lateral_deg": np.degrees(np.arctan2(axis[1], axis[2])),
            "flex_extension_deg": np.degrees(d.joint("flex_extension").qpos[0]),
            "feet_x_mm": foot[0] * 1000,
            "feet_y_mm": foot[1] * 1000,
        }, relative

    start, ref = measure(0)
    rows = []
    for item in audits:
        if not item["pass"] and not (
            diagnose and item["uninterrupted_ticks"] == int(run["period"])
        ):
            raise ValueError("Need uninterrupted verified positions")
        i = (item["rep"] - 1) * int(run["period"]) + int(item["bottom_tick"])
        now, parts = measure(i)
        end_tick = item["rep"] * int(run["period"])
        tail = [
            measure(t)[0]
            for t in range(
                max(end_tick - 49, end_tick - int(run["period"]) + 1), end_tick + 1
            )
        ]
        end = tail[-1]
        diff = np.array([s["trunk_lean_deg"] - start["trunk_lean_deg"] for s in tail])
        delta = ref - parts
        drop = start["hip_z_mm"] - now["hip_z_mm"]
        total = item["physical_prefix_peak_mm"]
        if not np.isclose(drop + delta.sum(), total, atol=1e-6, rtol=0):
            raise ValueError("Segment masses do not reproduce full COM motion")
        rows.append(
            dict(
                rep=item["rep"],
                passed=item["pass"],
                tick=i,
                com_drop_mm=total,
                **now,
                hip_drop_mm=drop,
                relative_core_mm=delta[0],
                relative_arms_mm=delta[1],
                relative_thighs_mm=delta[2],
                relative_lower_legs_mm=delta[3],
                foot_rearward_mm=start["feet_x_mm"] - now["feet_x_mm"],
                start_trunk_deg=start["trunk_lean_deg"],
                end_trunk_deg=end["trunk_lean_deg"],
                end_trunk_change_deg=diff[-1],
                tail_trunk_max_change_deg=np.max(np.abs(diff)),
                tail_trunk_range_deg=np.ptp(diff),
                end_trunk_lateral_change_deg=end["trunk_lateral_deg"]
                - start["trunk_lateral_deg"],
                end_lumbar_deg=end["flex_extension_deg"],
                end_lumbar_change_deg=end["flex_extension_deg"]
                - start["flex_extension_deg"],
                end_wrist_height_change_mm=end["wrist_z_mm"] - start["wrist_z_mm"],
                end_foot_rearward_mm=start["feet_x_mm"] - end["feet_x_mm"],
            )
        )
    return rows


def shape_table(archives, out, goal=400):
    """Compare the last complete attempt, even if the depth missed its target."""
    m = model()
    results = []
    for archive in archives:
        with np.load(archive / "serial.npz", allow_pickle=False) as f:
            run = dict(f)
        report = cycles(m, run, goal)
        last = report[-1]
        row = {"case": archive.name, **last}
        if all(a["pass"] for a in report[:-1]) and last["uninterrupted_ticks"] == int(
            run["period"]
        ):
            values = posture(m, run, [last], diagnose=True)[0]
            row.update(
                {
                    k: v
                    for k, v in values.items()
                    if k not in ("passed", "rep", "com_drop_mm", "tick")
                }
            )
        results.append(row)
    keys = list(dict.fromkeys(k for row in results for k in row))
    write_csv(out, [{k: r.get(k, "") for k in keys} for r in results])


def repeated(archive, out, goal=400):
    """All minima and limits use the same initial stance across repetitions."""
    with np.load(archive, allow_pickle=False) as f:
        run = dict(f)
    m = model()
    audits = cycles(m, run, goal)
    if len(audits) < 2 or not all(a["pass"] for a in audits):
        raise ValueError("Need at least two uninterrupted verified repetitions")
    h = run["metrics"]
    joints = run["joints"]
    t = np.arange(1, len(h) + 1) * 0.01
    period = int(run["period"])
    counts = len(audits)
    fig, (a, b, c, d) = layout(
        f"{goal:g} mm 徒手深蹲　|　连续 {counts} 次独立闭环控制",
        f"全程 {t[-1]:.2f} 秒，原版 354 路肌肉，身体与策略均未重置。每次计分都从最初的站立位置测量。",
        "髋膝高度差按重心最低点的关节中心计算，负值为髋低于膝。它与重心下降是两种指标，均不能单独认定为 ATG。",
        [
            "重心下降　(mm)　浅绿标出每次回站的末 0.5 秒",
            "双侧平均关节角　(°)",
            "重心与足部水平位移　(mm)",
            "最低点的髋中心相对膝中心高度　(mm)",
        ],
    )
    gray, green, rust, purple, blue = PALETTE
    for ax in (a, b, c):
        ax.set_xlim(0, t[-1])
        ax.set_xticks(
            np.linspace(0, t[-1], 2 * counts + 1),
            [f"{v:.2f}" if v else "0" for v in np.linspace(0, t[-1], 2 * counts + 1)],
        )
        ax.set_xlabel("时间 (s)")
        for i in range(1, counts + 1):
            end = period * 0.01 * i
            ax.axvspan(end - 0.5, end, color="#e5f2ee", alpha=0.88)
    a.plot(t, h[:, 2], lw=2.4, color=green)
    a.axhline(goal, ls="--", color=gray, lw=1)
    for i, r in enumerate(audits):
        x = (i * period + r["bottom_tick"]) * 0.01
        peak = r["physical_prefix_peak_mm"]
        a.plot(x, peak, "o", color=green, ms=5)
        a.text(
            x,
            peak + 15,
            f"{peak:.2f}",
            ha="center",
            color=green,
            weight="bold",
            fontsize=11,
        )
    a.set_ylim(-18, goal + 72)
    for j, (name, color) in enumerate(
        zip(["髋屈", "膝屈", "踝背屈"], [green, blue, rust], strict=True)
    ):
        b.plot(t, joints[:, j::3].mean(1), color=color, lw=1.9, label=name)
    b.set_ylim(-8, max(150, joints.max() + 35))
    b.legend(ncol=3, loc="upper right", frameon=False, fontsize=10)
    c.plot(t, h[:, 0], lw=1.8, color=blue, label="重心向后")
    c.plot(t, h[:, 1], lw=1.8, color=purple, label="重心向右")
    c.plot(t, h[:, 3], lw=1.8, color=green, label="足部最大距离")
    for y in (-30, 30):
        c.axhline(y, color=rust, ls="--", lw=1)
    c.set_ylim(-34, 49)
    c.legend(ncol=3, loc="upper right", frameon=False, fontsize=10)
    x = np.arange(counts)
    d.axhline(0, color=gray, linewidth=0.9)
    hip = []
    for key, dx, label, color in [
        ("R", -0.17, "右侧", green),
        ("L", 0.17, "左侧", blue),
    ]:
        heights = [r[f"hip_minus_knee_{key}_mm"] for r in audits]
        hip.extend(heights)
        bars = d.bar(x + dx, heights, 0.32, label=label, color=color)
        d.bar_label(bars, fmt="%+.2f", padding=3, fontsize=10)
    pad = max(2, np.ptp(hip) * 0.28)
    d.set_ylim(min(0, min(hip)) - pad, max(0, max(hip)) + pad * 1.7)
    d.set_xticks(x, [f"第 {i} 次" for i in range(1, counts + 1)])
    d.legend(ncol=2, frameon=False, loc="upper right", fontsize=10)
    fig.savefig(out.with_suffix(".png"), dpi=155)
    write_csv(out.with_suffix(".csv"), audits)
    write_csv(out.with_name(out.stem + "-geometry.csv"), posture(m, run, audits))


def training_log(root, seed, group):
    """Read one complete training run, preserving all failed steps."""
    updates = []
    path = root / f"{seed}-{group}"
    cfg = json.loads((path / "config.json").read_text())
    run = [
        json.loads(line) for line in (path / "learning.jsonl").read_text().splitlines()
    ]
    if (
        cfg["seed"] != seed
        or cfg["scalar"] != group.endswith("scalar")
        or cfg["episode"] != group.startswith("episode")
        or len(run) != cfg["updates"]
    ):
        raise ValueError("Training logs do not match the requested condition")
    for k, row in enumerate(run, 1):
        total = cfg["pairs"] * 2 * cfg["period"] * cfg.get("reps", 1)
        if (
            row["update"] != k
            or row["steps"] != k * total
            or not 0 <= row["valid"] <= total
            or row["episodes"] != 2 * cfg["pairs"]
        ):
            raise ValueError("Incomplete training budget")
        updates.append({"group": group, "training_seed": seed, **row})
    return cfg, updates


def training_data(root, seeds):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use independent, distinct training seeds")
    configs = set()
    updates = []
    trials = []
    for seed in seeds:
        for group in GROUPS:
            cfg, run = training_log(root, seed, group)
            updates.extend(run)
            configs.add(
                tuple(
                    cfg[k]
                    for k in [
                        "mujoco",
                        "goal",
                        "period",
                        "weights",
                        "web",
                        "updates",
                        "pairs",
                        "lr",
                        "sigma",
                        "low",
                        "high",
                    ]
                )
            )
        trials.extend(table(root / f"test-{seed}.csv"))
    if len(configs) != 1:
        raise ValueError("Unmatched physical experiment")
    baseline = table(root / "starting.csv")
    matched = {(float(r["motor_noise"]), int(r["noise_seed"])) for r in baseline}
    if (
        not matched
        or len(baseline) != len(matched)
        or any(not int(r["baseline"]) for r in baseline)
    ):
        raise ValueError("Invalid baseline")
    if len(trials) != len(matched) * len(seeds) * len(GROUPS):
        raise ValueError("Unfinished independent verification")
    for seed in seeds:
        for group in GROUPS:
            data = [r for r in trials if r["group"] == f"{seed}-{group}"]
            if {
                (float(r["motor_noise"]), int(r["noise_seed"])) for r in data
            } != matched or any(
                int(r["baseline"]) or r["weights"] != "policy" for r in data
            ):
                raise ValueError("Need matched, final reviews")
    # The baseline is extracted from an actual run to use the identical
    # frozen body. Give its rows their own group before aggregating.
    return updates, [
        {**r, "group": "base", "weights": "body"} for r in baseline
    ] + trials


def followup_trials(root, seeds, initial):
    baseline_path = root / "extra-baseline.csv"
    if not baseline_path.exists():
        return []
    separate = table(baseline_path)
    if not separate or not all(int(r["baseline"]) for r in separate):
        raise ValueError("Expected original feedback network in followup")
    samples = {int(r["noise_seed"]) for r in separate}
    if len(samples) != len(separate) or samples & {
        int(r["noise_seed"]) for r in initial
    }:
        raise ValueError("Independent verification reused a noise seed")
    rows = [{**r, "group": "base", "weights": "body"} for r in separate]
    for seed in seeds:
        part = table(root / f"extra-{seed}.csv")
        if len(part) != len(samples) * len(GROUPS):
            raise ValueError("Incomplete fresh verification")
        for name in GROUPS:
            test = [r for r in part if r["group"] == f"{seed}-{name}"]
            if {int(r["noise_seed"]) for r in test} != samples or any(
                int(r["baseline"]) or r["weights"] != "policy" for r in test
            ):
                raise ValueError(
                    "Fresh verification must re-evaluate all final policies"
                )
        rows.extend(part)
    if {float(r["motor_noise"]) for r in rows} != {
        max(float(r["motor_noise"]) for r in initial)
    }:
        raise ValueError("Use the original high-noise condition")
    return rows


def ppo(root, out, seeds):
    """Plot all updates and separate stochastic training from independent inference."""
    updates, trials = training_data(root, seeds)
    levels = sorted({float(r["motor_noise"]) for r in trials})
    fresh = followup_trials(root, seeds, trials)

    def runs(group, seed):
        return [
            r for r in updates if r["group"] == group and r["training_seed"] == seed
        ]

    def count(group, seed, level, dataset):
        name = "base" if group == "base" else f"{seed}-{group}"
        matched = [
            r
            for r in dataset
            if r["group"] == name and float(r["motor_noise"]) == level
        ]
        if len({int(r["noise_seed"]) for r in matched}) != len(matched):
            raise ValueError("A noise stream was counted twice")
        return sum(int(r["pass"]) for r in matched), len(matched)

    per_group = runs(GROUPS[0], seeds[0])[-1]["steps"]
    fig, (a, b, c, d) = layout(
        "400 mm 单蹲　|　PPO 能否增强纠偏能力？",
        f"每组 {len(seeds)} 个训练种子，每个种子 {per_group:,} 个控制步。起点相同，PPO 只训练纠偏幅度和价值网络。上排为训练采样，下排左图为独立复验。",
        "复验关闭策略探索。各组使用相同的误差序列，第二轮全换新序列。柱高为不同训练种子的平均成功率，黑点为各次训练。"
        if fresh
        else "复验关闭策略探索，同一组执行误差在各组重复使用。柱高为不同训练种子的平均成功率，黑点为各次训练。有效步只统计首次违例前的运动。",
        [
            "训练回报　/　每 4 轮平均",
            "训练蹲起通过率　(%)",
            "独立复验　/　不同兴奋误差下的成功率　(%)",
            f"更换误差序列　/　标准差 {levels[-1]:g} 下的成功率　(%)"
            if fresh
            else "有效物理步占比　(%)",
        ],
    )
    x = np.arange(len(levels))
    summary = []
    for i, group in enumerate(("base", *GROUPS)):
        color = PALETTE[i]
        active = [0] if group == "base" else seeds
        rates = []
        extra = []
        for seed in active:
            result = {k: count(group, seed, k, trials) for k in levels}
            values = [100 * n / den for n, den in result.values()]
            rates.append(values)
            training = runs(group, seed)
            row = {
                "group": group,
                "seed": seed,
                "steps": training[-1]["steps"] if training else 0,
                "valid": sum(r["valid"] for r in training),
                "decisions": sum(r["decisions"] for r in training),
                "seconds": training[-1]["seconds"] if training else 0,
                "kl": np.mean([r["kl"] for r in training]) if training else "",
            }
            for k, (n, den) in result.items():
                row[f"pass_{k:g}"] = n
                row[f"count_{k:g}"] = den
            if fresh:
                n, den = count(group, seed, levels[-1], fresh)
                row["extra_pass"] = n
                row["extra_total"] = den
                extra.append(100 * n / den)
            summary.append(row)
        where = x + (i - 2) * 0.171
        c.bar(where, np.mean(rates, axis=0), 0.156, color=color, label=NAMES[i])
        for rates_seed in rates:
            c.scatter(where, rates_seed, color="#263c4c", s=10, zorder=2)
        if group == "base":
            continue
        exp = [runs(group, seed) for seed in seeds]
        for panel, key in [(a, "returns"), (b, "successes")]:
            values = np.array(
                [
                    [r[key] * (100 / r["episodes"] if panel == b else 1) for r in run]
                    for run in exp
                ]
            )
            bins = np.arange(0, values.shape[1], 4)
            mean = [values[:, j : j + 4].mean() for j in bins]
            steps = [exp[0][min(j + 3, len(exp[0]) - 1)]["steps"] / 1000 for j in bins]
            panel.plot(steps, mean, marker="o", ms=5, lw=2, label=NAMES[i], color=color)
        if fresh:
            for delta, group_rates, alpha in [
                (-0.18, np.asarray(rates)[:, -1], 0.37),
                (0.18, extra, 1),
            ]:
                d.bar(i + delta, np.mean(group_rates), 0.33, color=color, alpha=alpha)
                d.scatter(
                    np.full(len(group_rates), i + delta),
                    group_rates,
                    color="#263c4c",
                    s=12,
                    zorder=2,
                )
                d.text(
                    i + delta,
                    max(group_rates) + 2,
                    f"{np.mean(group_rates):.1f}",
                    ha="center",
                    fontsize=9,
                )
        else:
            keep = np.array(
                [sum(r["valid"] for r in run) * 100 / per_group for run in exp]
            )
            d.bar(i, keep.mean(), 0.62, color=color)
            d.scatter(np.full(len(keep), i), keep, color="#263c4c", s=18, zorder=2)
            d.text(i, keep.max() + 3, f"{keep.mean():.1f}", ha="center", fontsize=10)
    for ax in (a, b):
        ax.set_xlabel("仿真控制步（千）")
        ax.set_xticks(steps, [f"{s:.1f}" for s in steps])
    lo, hi = a.get_ylim()
    a.set_ylim(lo, hi + 0.37 * (hi - lo))
    a.legend(
        ncol=2,
        frameon=False,
        fontsize=9.5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
    )
    c.set_xticks(x, [f"{v:g}" for v in levels])
    c.set_ylim(-3, 115)
    c.set_xlabel("肌肉兴奋误差标准差（灰色为未微调网络）")
    if fresh:
        main_count = f"count_{levels[-1]:g}"
        main_pass = f"pass_{levels[-1]:g}"
        highest = max(
            100
            * max(
                row[main_pass] / row[main_count], row["extra_pass"] / row["extra_total"]
            )
            for row in summary
        )
        d.set_ylim(-2, max(60, 1.18 * highest))
        before = summary[0]
        d.set_xlabel(
            f"浅色首轮 {before[main_count]} 条，深色新增 {before['extra_total']} 条（原网络各通过 {before[main_pass]}、{before['extra_pass']} 条）"
        )
        write_csv(out / "deep-ppo-extra.csv", fresh)
    else:
        d.set_ylim(0, 100)
    d.set_xticks(np.arange(1, 5), NAMES[1:], fontsize=9.5)
    fig.savefig(out / "deep-ppo.png", dpi=155)
    write_csv(out / "deep-ppo-steps.csv", updates)
    write_csv(out / "deep-ppo-tests.csv", trials)
    write_csv(out / "deep-ppo.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)
    r = sub.add_parser("repeated")
    r.add_argument("archive", type=Path)
    r.add_argument("out", type=Path)
    r.add_argument("--goal", type=float, default=400)
    s = sub.add_parser("shape")
    s.add_argument("out", type=Path)
    s.add_argument("archives", nargs="+", type=Path)
    s.add_argument("--goal", type=float, default=400)
    p = sub.add_parser("ppo")
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 42])
    args = vars(parser.parse_args())
    handler = {"ppo": ppo, "repeated": repeated, "shape": shape_table}[args.pop("task")]
    handler(**args)
