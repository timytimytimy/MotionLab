"""No updates. Does exploration prevent the baseline from reaching branch states?"""

import argparse
from pathlib import Path

import numpy as np
import torch

from motionlab.body.physics import model
from motionlab.experiments.studies._shared.branches import (
    BranchLearning,
    eligible_roots,
)
from motionlab.experiments.studies._shared.environment import Batch
from motionlab.experiments.studies._shared.network import Agent, synergy
from motionlab.experiments.studies._shared.tracking import read_info, save


@torch.no_grad()
def probe(m, root):
    seed = read_info(root, "A")["seed"]
    raw = dict(np.load(root / "web.npz"))
    reset = raw["reset"]
    standing = np.flatnonzero(reset[:, 1] == 0)
    goals, ix = np.unique(reset[standing, 0], return_index=True)
    if not np.all(reset[standing, 5:] == reset[standing[0], 5:]):
        raise ValueError("Assumes identical standing poses and activations")
    net = Agent(synergy(m, raw["stand"]))
    net.load_state_dict(
        torch.load(root / "A" / "final.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    copies = 4
    scales = np.array([0.0] + [s for s in (0.25, 0.5, 1.0) for _ in range(copies)])
    env = Batch(m, raw, seed, initial_rows=np.tile(standing[ix], len(scales)))
    rng = torch.Generator().manual_seed(seed + 7321)
    n = len(env.ds)
    scale = torch.tensor(np.repeat(scales, len(goals)), dtype=torch.float32)[:, None]
    live = np.ones(n, bool)
    valid = np.zeros(n, int)
    ready = np.zeros(n, bool)
    peak = np.zeros(n)
    local = BranchLearning(m, raw, seed + 822)
    tested = np.zeros(n, int)
    braked = np.zeros(n, int)
    reversed_count = np.zeros(n, int)
    base_braked = np.zeros(n, int)
    exposures = np.zeros(n, int)
    for _ in range(100):
        mu = net(env.obs())[0]
        e = net.sample(torch.zeros_like(mu[: copies * len(goals)]), rng)
        # Reuse exactly the same innovation for corresponding stochastic trials.
        delta = torch.cat([torch.zeros_like(mu[: len(goals)]), e, e, e])
        _, done, *_ = env.step((mu + scale * delta).clip(0, 1).numpy())
        live &= ~done
        valid += live
        s = env.current
        peak = np.where(live, np.maximum(peak, s["depth"]), peak)
        eligible = live & eligible_roots(env)
        for i in np.flatnonzero(eligible & ~ready):
            j, k = divmod(int(i), len(goals))
            local.fork.capture(env, env.obs(), i)
            local.fork.distance = 0.0
            # Four independent sets of branch directions per goal and seed.
            # A deterministic approach uses the same root for all four.
            reps = range(copies) if j == 0 else [(j - 1) % copies]
            for r in reps:
                local.rng.manual_seed(seed * 10000 + int(k) * 100 + r)
                local.search_once(net)
                tested[i] += 1
                trials = local.info["trials"]
                base_braked[i] += int(trials[0]["brake"])
                exposures[i] += sum(t["valid_steps"] == 32 for t in trials[1:])
                braked[i] += int(local.info["selected"] is not None)
                reversed_count[i] += int(any(t["turn"] for t in trials[1:]))
        ready |= eligible
    for i in range(n):
        j, k = divmod(i, len(goals))
        yield {
            "seed": seed,
            "goal_mm": int(goals[k]),
            "scale": scales[j],
            "rep": (j - 1) % copies + 1 if j else 0,
            "valid_ms": 10 * valid[i],
            "eligible": int(ready[i]),
            "near": int(peak[i] >= 0.7 * goals[k]),
            "reached": int(peak[i] >= goals[k]),
            "peak_mm": float(peak[i]),
            "sets": int(tested[i]),
            "survived_320": int(exposures[i]),
            "base_brakes": int(base_braked[i]),
            "selected_sets": int(braked[i]),
            "turn_sets": int(reversed_count[i]),
        }


def plot(path, rows):
    from matplotlib import font_manager
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from motionlab.experiments.studies._shared.graphics import FONT

    font_manager.fontManager.addfont(FONT)
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=FONT).get_name(),
            "font.size": 11,
        }
    )
    ink, muted, teal = "#193344", "#526E82", "#00776D"
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.6))
    fig.subplots_adjust(left=0.126, right=0.96, bottom=0.274, top=0.705, wspace=0.37)
    fig.text(
        0.046,
        0.886,
        "从第一步就加噪声，还能练到制动吗？",
        color=ink,
        weight="bold",
        fontsize=21,
    )
    fig.text(
        0.046,
        0.793,
        "固定 A 组最终权重   /   3 个种子、5 档训练深度   /   只改变进入分叉前的探索幅度",
        color=muted,
        fontsize=12,
    )
    levels = [0.0, 0.25, 0.5, 1.0]
    for i, (ax, title) in enumerate(
        zip(axes, ["到达可分叉状态的比例", "局部搜索中选出制动片段的比例"], strict=True)
    ):
        for j, v in enumerate(levels):
            group = [r for r in rows if float(r["scale"]) == v]
            n = sum(int(r["sets"]) for r in group) if i else len(group)
            hits = sum(int(r["selected_sets" if i else "eligible"]) for r in group)
            rate = hits / n if n else 0
            ax.barh(j, rate, height=0.52, color=teal if not j else "#7898AE")
            ax.text(
                rate + 0.02,
                j,
                f"{hits}/{n}" if n else "无起点",
                va="center",
                color=ink,
                weight="bold",
            )
        ax.set_title(title, loc="left", pad=13, color=ink, fontsize=14)
        ax.set_xlim(0, 1)
        ax.set_ylim(3.6, -0.6)
        ax.set_yticks(range(4), ["先不加噪声", "25% 幅度", "50% 幅度", "原幅度"])
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE9EF")
        ax.tick_params(length=0, pad=7, colors=muted)
        ax.spines[:].set_visible(False)
    fig.text(
        0.046,
        0.105,
        "无噪声时每个可用起点试 4 组不同扰动。其余条件每个任务试 4 次带噪声下降，在各次首个可用起点试 1 组。",
        color=ink,
        fontsize=11,
    )
    fig.text(
        0.046,
        0.046,
        "每组搜索包含 8 个候选和原策略对照。局部制动观察 320 ms，不代表已能起身。该诊断没有更新网络。",
        color=muted,
        fontsize=10.5,
    )
    fig.savefig(path.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    m = model()
    data = [r for root in args.roots for r in probe(m, root)]
    save(args.out, data)
    plot(args.out, data)
    for scale in (0.0, 0.25, 0.5, 1.0):
        group = [r for r in data if r["scale"] == scale]
        print(
            scale,
            len(group),
            *[sum(r[k] for r in group) for k in ("eligible", "near", "reached")],
            np.median([r["valid_ms"] for r in group]),
            *[
                sum(r[k] for r in group)
                for k in (
                    "sets",
                    "survived_320",
                    "base_brakes",
                    "selected_sets",
                    "turn_sets",
                )
            ],
        )
