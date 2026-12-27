"""Paired tests of the extra same-time joint reward. No reference at inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import metrics, save
from data import TRACK_JOINTS, TRACK_NAMES, VALID_DEPTHS, track_ids
from environment import Batch
from learn import assess
from network import Agent, synergy
from physics import mj, model
from reward import direction_hits

GOALS = (60, 80, 160, 180)
DURATION = 210
PROFILES = ("base", "tracking", "broad", "direction", "sign")


def movement_metrics(angles, ref, n):
    """Evaluate equal wall time; angle magnitude is never a gate in sign training."""
    if n < 50:
        return dict.fromkeys(
            [
                "hit10",
                "hit50",
                "useful50",
                "delta_error50_deg",
                "hip_hit50",
                "knee_hit50",
                "hip_travel_deg",
            ]
        )
    q, r = angles[:51], ref[:51]
    a, b = np.diff(q, axis=0), np.diff(r, axis=0)
    hits, active = direction_hits(a, b)
    # Disjoint 50 ms windows expose changes that cancel out over several commands.
    da, db = np.diff(q[::5], axis=0), np.diff(r[::5], axis=0)
    ok, moving = direction_hits(da, db)
    return {
        "hit10": hits.sum() / max(1, active.sum()),
        "hit50": ok.sum() / max(1, moving.sum()),
        "useful50": (ok & (abs(da) >= 0.25 * abs(db))).sum() / max(1, moving.sum()),
        "delta_error50_deg": np.rad2deg(abs(da - db)).mean(),
        "hip_hit50": ok[:, :2].sum() / max(1, moving[:, :2].sum()),
        "knee_hit50": ok[:, 2:4].sum() / max(1, moving[:, 2:4].sum()),
        "hip_travel_deg": np.rad2deg(q[-1, :2] - q[0, :2]).mean(),
    }


def profile(info):
    if "profile" in info:
        return info["profile"]
    if info.get("direction"):
        return "direction"
    if info.get("broad_tracking"):
        return "broad"
    return "tracking" if info.get("tracking") else "base"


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
def evaluate(root, m, out, arms=PROFILES[:2]):
    raw = dict(np.load(root / "web.npz"))
    if tuple(raw["track_names"]) != TRACK_NAMES:
        raise ValueError("Web angle order")
    ids = track_ids(m)
    models = {}
    summaries = []
    for arm in arms:
        path = root if arm == "base" else root / arm
        info = json.loads((path / "summary.json").read_text())
        if (
            profile(info) != arm
            or info.get("mujoco", "3.6.0") != mj.__version__
            or info["control"]
            or info["warm_only"]
        ):
            raise ValueError("Check the PPO arm and MuJoCo version before comparing")
        summaries.append(
            (info["seed"], info["steps"], info["updates"], info.get("duration"))
        )
        net = Agent(synergy(m, raw["stand"]))
        net.load_state_dict(
            torch.load(path / "final.pt", map_location="cpu", weights_only=True)
        )
        models[arm] = net.eval()
    if len(set(summaries)) != 1:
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
                **movement_metrics(angle, ref, n),
                **met,
            }


@torch.no_grad()
def bottom_check(root, m, arms, include_fixed=False):
    """A local test only: start at each training bottom, with no future input."""
    raw = dict(np.load(root / "web.npz"))
    seed = json.loads((root / "summary.json").read_text())["seed"]
    rows = np.flatnonzero(raw["reset"][:, 1] == 3)
    ids = track_ids(m)[:4]
    conditions = ("warm", *arms) + (("fixed",) if include_fixed else ())
    for arm in conditions:
        net = Agent(synergy(m, raw["stand"]))
        if arm != "fixed":
            path = root if arm in ("base", "warm") else root / arm
            file = "warm.pt" if arm == "warm" else "final.pt"
            net.load_state_dict(
                torch.load(path / file, map_location="cpu", weights_only=True)
            )
            net.eval()
        env = Batch(m, raw, seed, initial_rows=rows)
        q0 = env.current["q"][:, ids].copy()
        fixed = env.current["act"].copy()
        start = env.current["depth"].copy()
        live = np.ones(len(rows), dtype=bool)
        for k in range(1, 21):
            u = fixed if arm == "fixed" else net(env.obs())[0].clip(0, 1).numpy()
            _, done, *_ = env.step(u)
            live &= ~done
            if k not in (10, 20):
                continue
            delta = np.rad2deg(env.current["q"][:, ids] - q0)
            rise = start - env.current["depth"]
            for j, row in enumerate(rows):
                clip, i = raw["reset_ref"][row]
                goal, duration, _ = raw["train_clips"][clip]
                angles = raw["train_angles"][clip]
                ref_delta = angles[i + k, :4] - angles[i, :4]
                yield {
                    "seed": seed if arm != "fixed" else 0,
                    "arm": arm,
                    "goal_mm": goal,
                    "duration": duration,
                    "ms": 10 * k,
                    "valid": bool(live[j]),
                    "rise_mm": rise[j] if live[j] else None,
                    "hip_extension_deg": -delta[j, :2].mean() if live[j] else None,
                    "knee_extension_deg": -delta[j, 2:].mean() if live[j] else None,
                    "joint_directions_correct": int((delta[j] * ref_delta > 0).sum())
                    if live[j]
                    else None,
                    "bilateral_extension_and_rise": bool(
                        live[j] and (delta[j] < 0).all() and rise[j] > 0
                    ),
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
    names = list(dict.fromkeys(row["arm"] for row in group))
    for arm in names:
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
        f"{kind}训练    ·    {len(group) // len(names)} 个种子与左右侧均值",
        color="#50687B",
        fontsize=12,
    )
    for ax, i, title in zip(
        axes.flat, [0, 1, 2, 4], ["屈髋", "屈膝", "髋外展", "踝背屈"], strict=True
    ):
        for values, color, line, label in zip(
            series,
            ["#526880", "#D08232", "#83A8C6", "#8B71AC", "#CE628F", "#007C79"][
                : len(series)
            ],
            ["--"] + ["-"] * len(names),
            [
                "Web 参考",
                *[
                    {
                        "base": "原任务",
                        "tracking": "角度",
                        "broad": "宽角度",
                        "direction": "方向与幅度",
                        "sign": "纯方向",
                    }[name]
                    for name in names
                ],
            ],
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
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--all-profiles", action="store_true")
    comparison.add_argument(
        "--sign-only",
        action="store_true",
        help="Compare sign-only imitation against the base PPO reward",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    m = model()
    arms = PROFILES if args.all_profiles else PROFILES[:2]
    if args.sign_only:
        arms = ("base", "sign")
    results = [
        item for root in args.roots for item in evaluate(root, m, args.out, arms)
    ]
    save(args.out / "tracking.csv", results)
    if args.all_profiles or args.sign_only:
        bottom = [
            item
            for i, root in enumerate(args.roots)
            for item in bottom_check(root, m, arms, i == 0)
        ]
        save(args.out / "bottom.csv", bottom)
    if args.plot:
        chart(args.out, results, dict(np.load(args.roots[0] / "web.npz")), m)
