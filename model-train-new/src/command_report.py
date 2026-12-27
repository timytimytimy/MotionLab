"""Rebuild aggregate depth results without publishing weights or frame sequences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def log(folder):
    return [
        json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()
    ]


def report(root, out):
    out.mkdir(parents=True, exist_ok=True)
    curve = []
    arms = []
    ablation = []
    for mode in ("abc", "removal"):
        for d in sorted((root / mode).glob("*-*")):
            config = json.loads((d / "config.json").read_text())
            rows = log(d)
            if rows[-1]["step"] != 36864 or len(rows) != 25:
                raise ValueError(d)
            steps = rows[1:]
            name = d.name.split("-", 1)[1]
            for r in rows:
                for e in r.get("eval", []):
                    s = {"arm": name, "seed": config["seed"], "goal": e["goal"]}
                    h = min(e["valid_peak"], e["depth"])
                    ok = int(e["hit"] and e["joint_excess"] == 0)
                    if mode == "abc":
                        curve.append(
                            dict(
                                **s,
                                step=r["step"],
                                depth_before_failure_mm=h,
                                first=int(e["first"]),
                                hit=ok,
                                first_support_window_ms=min(e["valid_ms"], 2610),
                            )
                        )
                    if r is rows[-1]:
                        dst = arms if mode == "abc" else ablation
                        dst.append(
                            dict(
                                **s,
                                steps=r["step"],
                                train_s=r["train_s"],
                                failures=sum(l["failures"] for l in steps),
                                ends=sum(l["ends"] for l in steps),
                                training_events=sum(
                                    l["partial_success"] for l in steps
                                ),
                                kl=np.mean([l["kl"] for l in steps]),
                                applied_fraction=np.mean(
                                    [l["applied_step_fraction"] for l in steps]
                                ),
                                action_update_rms=np.mean([l["mu_rms"] for l in steps]),
                                first=int(e["first"]),
                                hit=ok,
                                streak=e["consecutive"],
                                first_valid_mm=h,
                                max_hold_error_mm=e["hold_mm"],
                                joint_excess_deg=e["joint_excess"],
                                valid_ms=e["valid_ms"],
                            )
                        )
    save(out / "goal-ppo.csv", arms)
    save(out / "goal-ppo-curve.csv", curve)
    save(out / "goal-removal.csv", ablation)
    exploration = []
    profiles = []
    for d in sorted((root / "fit").glob("*")):
        if not (d / "results.json").is_file():
            continue
        config = json.loads((d / "config.json").read_text())
        for e in log(d):
            exploration.append(dict(trial=d.name, **e))
        rows = json.loads((d / "results.json").read_text())
        for e in rows:
            profiles.append(
                {
                    "seed": config["seed"],
                    "skip": config["skip"] or "none",
                    "goal_mm": e["goal"],
                    "steps": log(d)[-1]["steps"] + 21 * 261,
                    "hit": int(e["hit"]),
                    "peak_mm": e["depth"],
                    "max_hold_error_mm": e["hold_mm"],
                    "drift_mm": e["drift"],
                    "foot_mm": e["foot"],
                    "strict_excess_deg": e["joint_excess"],
                }
            )
    save(out / "goal-search.csv", exploration)
    save(out / "goal-search-final.csv", profiles)
    curve = []
    offset = 0
    for d in ("latent", "refined"):
        for r in log(root / d):
            for i, g in enumerate(r["goals"]):
                curve.append(
                    {
                        "pass_id": d,
                        "update": r["update"],
                        "step": offset + r["steps"],
                        "goal_mm": g,
                        "before_mm": r["before"][i],
                        "mean_return": r["ret"][i],
                        "sample_hits": r["hit"][i],
                        "sample_count": r["actions"] // 2,
                        "kl": r["kl"],
                        "clip_fraction": r["clip"],
                        "sigma": r["sigma"],
                        "after_gain": r["gain"],
                        "after_curve": r["curve"],
                    }
                )
        offset = curve[-1]["step"]
    save(out / "goal-episodic.csv", curve)
    nominal = read(root / "verified/nominal.csv")
    save(
        out / "goal-verified.csv",
        [
            {
                k: float(v) if k not in ("violation", "first_violation_ms") else v
                for k, v in e.items()
            }
            for e in nominal
        ],
    )
    noise = read(root / "verified/noise.csv")
    checks = []
    for g in sorted({r["goal"] for r in noise}):
        for mode in ("0", "1"):
            sel = [r for r in noise if r["goal"] == g and r["closed"] == mode]
            if not sel:
                continue
            checks.append(
                {
                    "goal_mm": g,
                    "feedback": mode,
                    "n": len(sel),
                    "baseline_pass": sum(int(r["completion"]) for r in sel),
                    "controlled": sum(int(r["controlled"]) for r in sel),
                    "strict_hits": sum(int(r["on_target"]) for r in sel),
                    "joint_over": sum(float(r["excess"]) > 0 for r in sel),
                }
            )
    save(out / "goal-disturbance.csv", checks)
    plot(out, curve, exploration, nominal, checks)


def plot(out, curve, explore, nominal, checks):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties, fontManager

    from graphics import FONT

    fontManager.addfont(FONT)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.labelcolor": "#425569",
            "xtick.color": "#425569",
            "ytick.color": "#425569",
            "text.color": "#11283e",
            "axes.edgecolor": "#d2dce6",
            "lines.linewidth": 2.3,
        }
    )
    colors = ["#3c6cb8", "#008475", "#cb5725"]
    fig, ax = plt.subplots(2, 2, figsize=(14, 8.9))
    fig.subplots_adjust(
        left=0.076, right=0.965, bottom=0.13, top=0.84, hspace=0.66, wspace=0.26
    )
    fig.text(
        0.045,
        0.946,
        "同一份肌肉网络能按口令改变蹲幅，加深时的抗扰能力仍不足",
        fontsize=21,
    )
    fig.text(
        0.045,
        0.9,
        "MotionLab   /   原版 354 路肌肉   ·   固定身材与站姿   ·   重心相对起始站姿的下降量",
        fontsize=12,
        color="#4c657a",
    )
    a, b, c, d = ax.flat
    for z in ax.flat:
        z.set_axisbelow(True)
        z.spines[["top", "right"]].set_visible(False)
        z.grid(axis="y", color="#e1e9f0")

    def title(u, text):
        u.set_title(text, fontsize=14, loc="left", pad=13)

    title(a, "01    整蹲仿真搜索有效的肌肉反馈方向")
    a.axhspan(160, 165, color="#f6e8d9")
    for col, seed in zip(colors, ["7", "19", "42"], strict=True):
        ss = [r for r in explore if r["trial"] == seed]
        a.plot(
            [0] + [r["steps"] / 1e4 for r in ss],
            [ss[0]["before"]] + [r["depth"] for r in ss],
            "-o",
            ms=3.5,
            label="种子 " + seed,
            color=col,
        )
    a.set(xlabel="累计控制步数（万）", ylabel="运动峰值（mm）", ylim=(118, 168))
    a.legend(frameon=False, ncol=3, loc="lower right", fontsize=9)
    title(b, "02    清零响应幅度后，PPO 重学口令")
    b.axvline(34 * 261 * 18 / 1e4, color="#8698a8", ls=":", lw=1.4)
    for col, g in zip(colors[1:], (140, 160), strict=True):
        ss = [r for r in curve if r["goal_mm"] == g]
        b.axhspan(g, g + 5, color=col, alpha=0.09)
        b.plot(
            [(r["step"] - 261 * 18) / 1e4 for r in ss] + [curve[-1]["step"] / 1e4],
            [r["before_mm"] for r in ss]
            + [float(r["first_peak_mm"]) for r in nominal if int(r["goal_mm"]) == g],
            color=col,
            label=f"{g} mm",
        )
    b.set(
        xlabel="本阶段累计控制步数（万）",
        ylabel="确定性运动峰值（mm）",
        ylim=(118, 168),
    )
    b.legend(frameon=False, ncol=2, fontsize=10, loc="lower right")
    title(c, "03    无扰动首蹲，含六个未训练的中间口令")
    c.fill_between(
        [120, 160], [120, 160], [125, 165], color="#dce8ee", label="要求区间"
    )
    for trained, color, name in (
        (True, colors[1], "训练口令"),
        (False, colors[0], "中间口令"),
    ):
        pts = [
            (int(r["goal_mm"]), float(r["first_peak_mm"]))
            for r in nominal
            if (int(r["goal_mm"]) in (120, 140, 160)) == trained
        ]
        c.scatter(
            *zip(*pts), label=name, s=64, edgecolors="white", color=color, zorder=2
        )
    c.set(
        xlabel="口令（mm）",
        ylabel="实际运动峰值（mm）",
        xlim=(118, 162),
        ylim=(117, 169),
    )
    c.legend(frameon=False, fontsize=10)
    title(d, "04    兴奋扰动下的命中次数，每档 32 次")
    ids = np.arange(3)
    for x, r in enumerate([e for e in checks if e["feedback"] == "1"]):
        for i, (field, col) in enumerate(
            (("baseline_pass", "#c4d8e8"), ("strict_hits", colors[1]))
        ):
            value = r[field]
            pos = x + (0.17 if i else -0.17)
            d.bar(
                pos,
                value,
                color=col,
                width=0.32,
                label=["原验收", "加深度误差与关节检查"][i] if x == 0 else None,
            )
            d.text(pos, value + 0.55, str(value), ha="center", fontsize=11)
    d.set(
        xticks=ids,
        xticklabels=["120 mm", "140 mm", "160 mm"],
        ylabel="通过次数",
        ylim=(0, 37),
    )
    d.legend(loc="upper right", fontsize=10, frameon=False)
    fig.text(
        0.045,
        0.036,
        "前两图训练预算分列。口令命中要求完整回站、两脚持续承重、独立关节未越界且达到口令至口令 + 5 mm。",
        fontsize=10.5,
        color="#4c657a",
    )
    fig.savefig(out / "goal.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    report(**vars(p.parse_args()))
