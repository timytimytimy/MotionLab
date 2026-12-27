"""Paired tests of the extra same-time joint reward. No reference at inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import metrics, save
from data import TRACK_JOINTS, TRACK_NAMES, VALID_DEPTHS, track_ids
from learn import assess
from network import Agent, synergy
from physics import model

GOALS = (60, 80, 160, 180)
DURATION = 210


def reference(web, goal):
    split = "valid" if goal in VALID_DEPTHS else "train"
    clips = web[split + "_clips"]
    (index,) = np.flatnonzero((clips[:, 0] == goal) & (clips[:, 1] == DURATION))
    return web[split + "_angles"][index, : clips[index, 2]]


def differences(angles, ref, n):
    # Position zero is the reset, not the outcome of the first command.
    deg = np.abs(np.rad2deg(angles[1 : n + 1] - ref[1 : n + 1]))
    if not n:
        return dict.fromkeys(["mean_deg", "first_500ms_deg", *TRACK_JOINTS])
    return {
        "mean_deg": deg.mean(),
        "first_500ms_deg": deg[:50].mean() if n >= 50 else None,
        **dict(zip(TRACK_JOINTS, deg.reshape(n, -1, 2).mean(axis=(0, 2)), strict=True)),
    }


@torch.no_grad()
def evaluate(root, m, out):
    raw = dict(np.load(root / "web.npz"))
    if tuple(raw["track_names"]) != TRACK_NAMES:
        raise ValueError("Web angle order")
    ids = track_ids(m)
    models = {}
    summaries = []
    for arm, path in [("base", root), ("tracking", root / "tracking")]:
        info = json.loads((path / "summary.json").read_text())
        if (
            info.get("tracking", False) != (arm == "tracking")
            or info["control"]
            or info["warm_only"]
        ):
            raise ValueError(
                "Expected joint prediction + PPO with and without tracking"
            )
        summaries.append(
            (info["seed"], info["steps"], info["updates"], info.get("duration"))
        )
        net = Agent(synergy(m, raw["stand"]))
        net.load_state_dict(
            torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        )
        models[arm] = net.eval()
    if summaries[0] != summaries[1]:
        raise ValueError("Unpaired seed or PPO budget")
    seed, steps, _, duration = summaries[0]
    if duration not in (None, DURATION):
        raise ValueError("Evaluation assumes the default or 210-step movement")
    # Hand assess() only the physical initialization. The reference is read later.
    init = {k: raw[k] for k in ("stand", "activation")}
    for goal in GOALS:
        results = {}
        for arm, net in models.items():
            tag = f"{seed}_{arm}_{goal}"
            assess(net, m, init, goal, out, tag)
            run = dict(np.load(out / (tag + ".npz")))
            results[arm] = (metrics(run, goal), run["states"][:, ids])
        ref = reference(raw, goal)
        n = min(
            len(ref) - 1, *(round(met["prefix_s"] * 100) for met, _ in results.values())
        )
        for arm, (met, angle) in results.items():
            yield {
                "seed": seed,
                "duration": duration or "mixed",
                "steps": steps,
                "goal_mm": goal,
                "arm": arm,
                "held_out": goal in VALID_DEPTHS,
                "matched_frames": n,
                **differences(angle, ref, n),
                **met,
            }


def chart(out, results, raw, m):
    """Draw bilateral joint means only over time shared by all valid trials."""
    from matplotlib import font_manager
    from matplotlib import pyplot as plt

    from graphics import FONT

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
        }
    )
    group = [row for row in results if row["goal_mm"] == 160]
    last = min(int(row["matched_frames"]) for row in group)
    if last < 1:
        raise ValueError("No shared prefix")
    time = np.arange(last + 1) / 100
    ids = track_ids(m)

    def degrees(q):
        angles = np.rad2deg(q[: last + 1]).reshape(-1, 5, 2).mean(2)
        angles[:, 2] *= -1  # convert adduction to abduction
        return angles

    series = [degrees(reference(raw, 160))]
    for arm in ("base", "tracking"):
        data = []
        for row in group:
            if row["arm"] == arm:
                with np.load(out / f"{row['seed']}_{arm}_160.npz") as tr:
                    data.append(degrees(tr["states"][:, ids]))
        series.append(np.mean(data, axis=0))
    ink = "#153249"
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7))
    fig.subplots_adjust(
        top=0.78, left=0.074, right=0.97, bottom=0.16, hspace=0.47, wspace=0.17
    )
    fig.text(
        0.06,
        0.925,
        "徒手深蹲    /    160 mm 目标的关节角度",
        color=ink,
        fontsize=19,
        weight="bold",
    )
    kind = "混合节奏" if str(group[0]["duration"]) == "mixed" else "单一节奏"
    fig.text(
        0.06,
        0.86,
        f"{kind}训练    ·    {len(group) // 2} 个种子与左右侧均值",
        color="#50687B",
        fontsize=12,
    )
    for ax, i, title in zip(
        axes.flat, [0, 1, 2, 4], ["屈髋", "屈膝", "髋外展", "踝背屈"], strict=True
    ):
        for values, color, line, label in zip(
            series,
            ["#526880", "#D08232", "#007C79"],
            ["--", "-", "-"],
            ["Web 参考", "原奖励", "加角度奖励"],
            strict=True,
        ):
            ax.plot(
                time,
                values[:, i],
                color=color,
                linestyle=line,
                label=label,
                linewidth=2.3,
            )
        ax.grid(axis="y", color="#DFE7ED")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#50687B")
        ax.set_title(f"{title}  (°)", loc="left", pad=8, color=ink, fontsize=13)
        ax.set_xlim(0, time[-1])
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.91),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.06,
        0.046,
        f"横轴为站立出发后的秒数，仅比较所有试验都未失稳的前 {last / 100:.2f} 秒。虚线为 2.10 秒节奏的参考，仅在评估时叠加。",
        color="#50687B",
    )
    fig.savefig(out / "tracking.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    m = model()
    results = [item for root in args.roots for item in evaluate(root, m, args.out)]
    save(args.out / "tracking.csv", results)
    if args.plot:
        chart(args.out, results, dict(np.load(args.roots[0] / "web.npz")), m)
