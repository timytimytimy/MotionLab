"""Plot physical audits, not the score of an unverified optimizer branch."""

import argparse
import csv
from pathlib import Path

import numpy as np

from deep_audit import write_csv
from deep_reference import feasibility
from deep_search import reference
from physics import model


def inverse_summary(m, path):
    """Evaluate the identical offline path at three speeds, including every tick."""
    results = []
    for t in [200, 300, 400]:
        q, v, _, _ = reference(path, m, t, 61)
        a = np.gradient(v, 0.01, axis=0)
        r = [feasibility(m, q[i], v[i], a[i]) for i in range(t + 1)]
        joint = np.array([x["joint_Nm"] for x in r])
        results.append(
            {
                "movement_s": t * 0.01,
                "samples": len(r),
                "max_joint_residual_Nm": float(joint.max()),
                "peak_time_s": float(joint.argmax() * 0.01),
                "max_root_residual_N": max(x["root_force_N"] for x in r),
                "max_root_residual_Nm": max(x["root_moment_Nm"] for x in r),
                "bottom_joint_residual_Nm": float(joint[t // 2]),
            }
        )
    return results


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def setup():
    import matplotlib as mpl
    from matplotlib.font_manager import FontProperties, fontManager

    from graphics import FONT

    fontManager.addfont(FONT)
    mpl.rcParams.update(
        {
            "font.family": FontProperties(fname=FONT).get_name(),
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.labelcolor": "#415468",
            "xtick.color": "#415468",
            "ytick.color": "#415468",
            "text.color": "#11283e",
            "axes.edgecolor": "#d2dce6",
            "lines.linewidth": 2.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def chart(rollout, out):
    import matplotlib.pyplot as plt

    setup()
    with np.load(rollout, allow_pickle=False) as r:
        h, j, f = r["metrics"], r["joints"], r["loads"]
    t = np.arange(1, len(h) + 1) / 100.0
    ablations = table(out / "deep-fitted.csv")
    if len(h) != 461 or not any(
        a["mode"] == "encoded" and a["precision"] == "float32" and int(a["pass"])
        for a in ablations
    ):
        raise ValueError("First verify the independent network test")
    noise = table(out / "deep-noise.csv")
    green, blue, rust = "#007e71", "#376ab0", "#bd542e"
    fig, ax = plt.subplots(2, 2, figsize=(14, 9.1))
    fig.subplots_adjust(
        left=0.077, right=0.956, top=0.825, bottom=0.125, hspace=0.48, wspace=0.29
    )
    fig.text(
        0.055, 0.938, "400 mm 徒手深蹲　|　独立闭环复验", fontsize=21, weight="bold"
    )
    fig.text(
        0.055,
        0.885,
        "固定站姿，354 路肌肉，神经网络每 40 ms 发出一次指令。单精度推理，MuJoCo 双精度仿真。",
        fontsize=12,
    )
    a, b, c, d = ax.flat
    for g, name in zip(
        [a, b, c, d],
        [
            "重心下降与回站　(mm)",
            "双侧平均关节角　(°)",
            "首次违例前的持续时间　(s)",
            "不同执行噪声下完成蹲起的次数",
        ],
        strict=True,
    ):
        g.set_title(name, loc="left", fontsize=14, pad=12)
        g.set_axisbelow(True)
        g.grid(axis="y" if g != c else "x", color="#e4ebf2", lw=0.8)
    a.fill_between([t[-1] - 0.5, t[-1]], -25, 435, color="#e4f4f1")
    a.axhline(400, color="#9eabb5", ls="--", lw=1.5)
    a.plot(t, h[:, 2], color=green)
    k = int(h[:, 2].argmax())
    a.plot(t[k], h[k, 2], "o", color=green)
    a.annotate(
        f"{h[k, 2]:.2f} mm", (t[k], h[k, 2]), xytext=(t[k] + 0.85, 344), color=green
    )
    a.text(t[-1] - 0.25, 192, "站稳", color=green, ha="center")
    a.set_ylim(-20, 432)
    for i, (s, col) in enumerate(
        zip(["髋", "膝", "踝"], [blue, green, rust], strict=True)
    ):
        b.plot(t, j[:, [i, i + 3]].mean(1), label=s, color=col)
    b.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.25))
    for g in (a, b):
        g.set_xlim(0, t[-1])
        g.set_xlabel("时间 (s)")
    keys = [
        "nominal",
        "flat",
        "feedback",
        "gated",
        "responsive",
        "encoded_flat",
        "encoded",
    ]
    labels = [
        "仅拟合发力",
        "扰动下保持",
        "共同拟合",
        "去纠偏",
        "分支纠偏",
        "新编码去纠偏",
        "新编码和纠偏",
    ]
    for offset, key, col, name in [
        (-0.18, "float64", blue, "双精度"),
        (0.18, "float32", green, "单精度"),
    ]:
        rows = {r["mode"]: r for r in ablations if r["precision"] == key}
        vals = [float(rows[k]["uninterrupted_ticks"]) / 100 for k in keys]
        c.barh(np.arange(len(keys)) + offset, vals, height=0.33, color=col, label=name)
    c.set_yticks(range(len(keys)), labels, fontsize=9)
    c.axvline(t[-1], color="#8b9aa6", ls="--", lw=1)
    c.set_xlim(0, 4.85)
    c.invert_yaxis()
    c.legend(
        ncol=2,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.245),
        fontsize=10,
    )
    levels = sorted({float(r["motor_noise"]) for r in noise})
    passed = [
        sum(int(r["pass"]) for r in noise if float(r["motor_noise"]) == z)
        for z in levels
    ]
    total = [sum(float(r["motor_noise"]) == z for r in noise) for z in levels]
    xs = np.arange(len(levels))
    d.bar(xs, total, color="#e9eff5", width=0.64)
    d.bar(xs, passed, color=green, width=0.64)
    for i, (y, n) in enumerate(zip(passed, total, strict=True)):
        d.text(i, y + 0.12, f"{y}/{n}", ha="center", fontsize=11)
    d.set_xticks(xs, [f"1e{int(np.log10(x))}" for x in levels])
    d.set_ylim(0, max(total) + 1)
    d.set_xlabel("单路兴奋的噪声标准差（每 10 ms 独立采样）")
    fig.text(
        0.055,
        0.031,
        f"单脚最低支撑力 {f[:, :, :2].min():.1f} N　·　最大足部水平位移 {h[:, 3].max():.2f} mm　·　固定身体和起点。五次噪声试验使用同一网络，仅更换执行噪声种子。",
        fontsize=10.5,
        color="#405366",
    )
    fig.savefig(out / "deep-control.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("rollout", type=Path)
    p.add_argument("out", type=Path)
    opts = p.parse_args()
    write_csv(opts.out / "deep-rates.csv", inverse_summary(model(), opts.reference))
    chart(opts.rollout, opts.out)
