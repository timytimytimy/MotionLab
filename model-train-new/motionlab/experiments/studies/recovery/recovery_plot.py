"""Matched frozen-policy recovery search. Only logged candidates are plotted."""

from pathlib import Path

import numpy as np

from motionlab.experiments.studies._shared.graphics import FONT

ARMS = ("single", "multi")
LABELS = ("单段探索", "四段探索")
COLORS = ("#A24B21", "#00766C")
ROUNDS, CANDIDATES, STEPS, MS = 8, 16, 64, 10
LIMIT = STEPS * MS


def _aggregate(rows):
    """One vote per starting state, including every early termination."""

    def identity(r):
        return r["seed"], r["goal_mm"], r["level"]

    roots = sorted({identity(r) for r in rows})
    if not roots:
        raise ValueError("No recovery candidates")
    index = {root: i for i, root in enumerate(roots)}
    duration = np.full((2, len(roots), ROUNDS, CANDIDATES), -1, dtype=int)
    reached = np.zeros(duration.shape[:2], dtype=bool)
    qualified = np.zeros_like(reached)
    for r in rows:
        a, k = ARMS.index(r["arm"]), index[identity(r)]
        g, c, n = r["generation"] - 1, r["candidate"], r["valid_steps"]
        if not (0 <= g < ROUNDS and 0 <= c < CANDIDATES and 0 <= n <= STEPS):
            raise ValueError("Invalid candidate index or duration")
        if not all(v == int(v) for v in (g, c, n)):
            raise ValueError("Expected whole steps and candidate indices")
        g, c = int(g), int(c)
        if duration[a, k, g, c] >= 0:
            raise ValueError("Duplicate recovery candidate")
        duration[a, k, g, c] = n * MS
        reached[a, k] |= bool(r["reached"])
        qualified[a, k] |= bool(r["qualified"])
    if (duration < 0).any():
        raise ValueError("Unpaired starting states or incomplete search budget")
    best = np.maximum.accumulate(duration.max(axis=3), axis=2)
    return roots, best, reached, qualified


def render(out: Path, rows: list[dict]):
    """Write a Chinese two-panel report without changing the caller's plot style."""
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure

    roots, best, reached, qualified = _aggregate(rows)
    count = len(roots)
    means = best.mean(axis=1)
    longest = best[:, :, -1]
    ink, muted, rule = "#173548", "#4E6B7E", "#DCE6EB"
    font_manager.fontManager.addfont(FONT)
    family = font_manager.FontProperties(fname=FONT).get_name()
    with rc_context(
        {"font.family": family, "font.size": 11, "axes.unicode_minus": False}
    ):
        fig = Figure(figsize=(15, 9))

        def label(x, y, text, size=11, color=ink, align="left"):
            fig.text(x, y, text, fontsize=size, color=color, ha=align, va="center")

        label(0.04, 0.943, "深蹲恢复    /    冻结权重的探索实验", 22)
        label(
            0.96,
            0.943,
            f"两组共用 {count} 个起点    ·    每起点 {ROUNDS} 轮 × {CANDIDATES} 个候选    ·    每个候选 {STEPS} 步",
            12,
            muted,
            "right",
        )
        label(
            0.04,
            0.892,
            "单段从 0 ms 开始，四段从 0、120、240、360 ms 依次开始。每段探索持续 80 ms。",
            11,
            muted,
        )
        label(0.04, 0.836, "搜索预算增加后，有效时间延长了吗？", 15)
        label(
            0.04,
            0.794,
            "各起点取截至本轮的最长有效时间，再对起点取平均（ms）",
            11,
            muted,
        )
        ax = fig.add_axes([0.08, 0.49, 0.36, 0.235])
        x = np.arange(1, ROUNDS + 1) * CANDIDATES
        for i, vals in enumerate(means):
            ax.plot(
                x,
                vals,
                label=LABELS[i],
                color=COLORS[i],
                lw=2.5,
                ls=("-" if i == 0 else "--"),
                marker="so"[i],
                markerfacecolor=("white" if i == 0 else COLORS[i]),
                markersize=8 - 3 * i,
                markeredgewidth=1.6,
            )
        ax.set_xticks(x)
        ax.set_xlabel("每个起点累计搜索的候选数", color=muted, labelpad=7)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=rule)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(-0.02, 1.0),
            frameon=False,
            ncol=2,
            labelcolor=ink,
        )
        lo = max(0, 10 * np.floor(means.min() / 10) - 10)
        hi = min(LIMIT, 10 * np.ceil(means.max() / 10) + 10)
        ax.set_ylim(lo - 1, hi + 1)
        ax.set_yticks(np.linspace(lo, hi, 5))

        label(0.04, 0.345, "同预算下有多少起点达标？", 15)
        names = ("平均最长时长", f"满 {LIMIT} ms", "限深达标", "恢复合格")
        for i in range(2):
            label(0.275 + 0.115 * i, 0.300, LABELS[i], 12, COLORS[i], "center")
        for j, name in enumerate(names):
            y = 0.255 - j * 0.042
            label(0.045, y, name)
            for i in range(2):
                if j == 0:
                    text = f"{means[i, -1]:.1f} ms"
                else:
                    metric = (longest == LIMIT, reached, qualified)[j - 1]
                    text = f"{metric[i].sum()} / {count}"
                label(0.275 + 0.115 * i, y, text, 12, COLORS[i], "center")

        label(0.495, 0.836, "每个起点的最长有效时间", 15)
        grid = fig.add_axes([0.488, 0.117, 0.483, 0.693])
        grid.set(xlim=(0, 1), ylim=(count + 0.1, -1.1))
        grid.axis("off")
        for x0, header in zip(
            (0.05, 0.169, 0.285), ("种子", "目标 mm", "分叉层"), strict=True
        ):
            grid.text(x0, -0.54, header, ha="center", va="center", color=muted)
        for a, x0 in enumerate((0.36, 0.68)):
            grid.text(
                x0 + 0.14,
                -0.54,
                LABELS[a] + "（ms）",
                ha="center",
                va="center",
                color=COLORS[a],
            )
        for k, (seed, goal, level) in enumerate(roots):
            if k % 2 == 0:
                grid.axhspan(k, k + 1, facecolor="#F2F6F8", zorder=-1)
            if k and roots[k - 1][0] != seed:
                grid.axhline(k, color=rule)
            y = k + 0.5
            for x0, txt in zip(
                (0.05, 0.169, 0.285),
                (f"{seed:g}", f"{goal:g}", f"{level:g}%"),
                strict=True,
            ):
                grid.text(x0, y, txt, color=ink, va="center", ha="center")
            for a, x0 in enumerate((0.36, 0.68)):
                v = longest[a, k]
                grid.barh(y, 0.188, height=0.24, left=x0, color="#E2EAF0")
                grid.barh(y, 0.188 * v / LIMIT, height=0.24, left=x0, color=COLORS[a])
                grid.text(x0 + 0.258, y, str(v), color=ink, va="center", ha="right")
                if qualified[a, k]:
                    grid.scatter(x0 + 0.284, y, s=33, color=COLORS[a])
        label(
            0.04,
            0.068,
            "限深达标要求 640 ms 全程有效、达到目标且超深不超过 15 mm。恢复合格还要求扣除超深后回升至少目标的 10%、双膝伸展、末段向上。",
            11,
            muted,
        )
        label(
            0.04,
            0.031,
            "时长旁的圆点表示该起点找到至少一个合格恢复候选。未找到仅反映本轮搜索结果。局部恢复仍需从站立出发验证完整蹲起。",
            11,
            muted,
        )
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / "recovery.png", dpi=145)


def motion(out, rows):
    """Align root travel, COM travel, and foot loads at take-over."""
    from matplotlib import font_manager, rc_context
    from matplotlib.figure import Figure

    font_manager.fontManager.addfont(FONT)
    family = font_manager.FontProperties(fname=FONT).get_name()
    data = [r for r in rows if r["arm"] == "multi"]

    def values(k):
        return np.asarray([r[k] for r in data])

    t = values("ms")
    handoff = 44
    assert t[handoff] == 440 and t[-1] == 640
    with rc_context(
        {"font.family": family, "font.size": 12, "axes.unicode_minus": False}
    ):
        fig = Figure(figsize=(11, 7.3))
        top, base = fig.subplots(2, 1, sharex=True)
        fig.subplots_adjust(left=0.11, right=0.96, top=0.82, bottom=0.14, hspace=0.16)
        fig.text(
            0.06, 0.93, "伸膝后，为什么重心又开始下降？", fontsize=21, color="#173548"
        )
        fig.text(
            0.06,
            0.87,
            "四段探索  /  种子 42，目标 60 mm，40% 分叉  /  440 ms 后由网络独立控制",
            color="#4E6B7E",
        )
        for ax in (top, base):
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#D0DDE3")
            ax.grid(axis="y", color="#E4EAED")
            ax.set_xlim(440, 640)
            ax.axvspan(540, 640, color="#F8EADF", alpha=0.55)
        for col, k, label in zip(
            COLORS, ("root_mm", "com_mm"), ("骨盆根节点", "全身重心"), strict=True
        ):
            y = values(k)
            top.plot(t, y - y[handoff], lw=2.6, color=col, label=label)
        top.set_ylim(-2, 19)
        top.set_ylabel("上升量（mm）")
        top.legend(loc="upper left", frameon=False)
        weight = data[0]["weight_n"]
        base.axhline(weight, color=COLORS[0], ls="--", label=f"体重 {weight:.0f} N")
        base.plot(
            t,
            values("right_n") + values("left_n"),
            lw=2.5,
            color=COLORS[1],
            label="双脚合力",
        )
        base.set_ylim(650, 950)
        base.set_ylabel("竖直力（N）")
        base.legend(loc="upper left", frameon=False, ncol=2)
        base.set_xlabel("分叉后的时间（ms）")
        fig.text(
            0.11,
            0.032,
            "浅橙色标出最后 100 ms。位移从交回网络时算起，足底竖直力为每 10 ms 的均值。",
            color="#4E6B7E",
        )
        fig.savefig(out / "recovery-motion.png", dpi=145)
