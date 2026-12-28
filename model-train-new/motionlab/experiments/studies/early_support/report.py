"""Paired reports for the 350 mm stance. Never count a planning fork as a policy win."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from motionlab.data.artifacts import sha, write_csv


def read(path):
    return json.loads(path.read_text())


def records(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def checked(path):
    config = read(path / "config.json")
    summary = read(path / "summary.json")
    curve = [json.loads(s) for s in (path / "curve.jsonl").read_text().splitlines()]
    tests = records(path / "evaluation.csv")
    if not tests or not curve:
        raise ValueError(f"Missing measurements at {path}")
    if (path / "policy.pt").exists() and sha(path / "policy.pt") != summary["policy"]:
        raise ValueError(f"Deployment weights changed in {path}")
    return config, summary, curve, tests


def pairs(rows, start, count, sigma):
    keys = {
        (mode, seed)
        for mode in ("live", "playback_control")
        for seed in range(start, start + count)
    }
    seen = {(r["test"], int(r["seed"])): r for r in rows}
    if set(seen) != keys | {("clean", 0)} or len(seen) != len(rows):
        raise ValueError("Require exactly one clean trial and one pair per seed")
    if int(seen[("clean", 0)]["success"]) != 1 or any(
        float(seen[k]["sigma"]) != sigma for k in keys
    ):
        raise ValueError("Incorrect control or error scale")
    return [
        int(seen[("live", s)]["success"]) for s in range(start, start + count)
    ], sum(
        int(seen[("playback_control", s)]["success"])
        for s in range(start, start + count)
    )


def verify(folder, digest, seed, count, level, continuous=True):
    summary = read(folder / "summary.json")
    rows = records(folder / "evaluation.csv")
    if summary["weights"] != digest or summary.get("continuous", False) != continuous:
        raise ValueError(f"Wrong policy or error schedule at {folder}")
    if summary["test_steps_2ms"] != sum(int(t["attempt_ticks"]) * 5 for t in rows):
        raise ValueError("Simulation count mismatch")
    return pairs(rows, seed, count, level)


def validate_pair(left, right):
    ca, sa, la, ta = left
    cb, sb, lb, tb = right
    opts = [
        {k: v for k, v in cfg["options"].items() if k not in ("out", "reference")}
        for cfg in (ca, cb)
    ]
    inputs = [
        {k: v for k, v in cfg["inputs"].items() if k != "score"} for cfg in (ca, cb)
    ]
    if (
        opts[0] != opts[1]
        or inputs[0] != inputs[1]
        or ca["inputs"]["score"]
        or not cb["inputs"]["score"]
        or ca["environment"] != cb["environment"]
    ):
        raise ValueError("Unmatched controls, policy inputs, or scoring")
    for k in ("gamma", "gae_lambda", "clip", "block", "period"):
        if ca[k] != cb[k]:
            raise ValueError("Different training settings")
    if ta[0] != tb[0]:
        raise ValueError("Different evaluation at update zero")
    for c, s, curve, tests in (left, right):
        o = c["options"]
        budget = 5 * o["lanes"] * c["period"]
        if [i["update"] for i in curve] != list(range(1, o["updates"] + 1)) or [
            int(r["update"]) for r in tests
        ] != [0, 1, 4, 8]:
            raise ValueError("Incomplete PPO curve or native evaluations")
        if s["steps"] != budget * o["updates"] or s["accepted"] != sum(
            r["epochs_accepted"] for r in curve
        ):
            raise ValueError("PPO budget mismatch")
        if any(
            r["steps"] != budget
            or not 0 <= r["kl"] <= o["kl"]
            or not 0 <= r["initial_kl"] <= 1e-12
            for r in curve
        ):
            raise ValueError("Invalid simulator budget or probability replay")


def export(root, out):
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    curves = []
    checks = []

    def compare(name, sub, seed, n, level, continuous=True):
        info = read(root / name / "summary.json")
        hits, play = verify(root / sub, info["policy"], seed, n, level, continuous)
        checks.append(
            dict(
                policy=name,
                suite=sub,
                first_seed=seed,
                n=n,
                error_std=level,
                mode="continuous" if continuous else "first",
                closed_loop=sum(hits),
                fixed_actions=play,
                failed_seeds=" ".join(
                    str(seed + i) for i, ok in enumerate(hits) if not ok
                ),
                steps_2ms=read(root / sub / "summary.json")["test_steps_2ms"],
            )
        )
        return hits

    early = []
    for suffix in ("logit", "tangent"):
        name = "58-" + suffix
        c, s, curve, tests = checked(root / name)
        if s["steps"] != 737280 or sum(r["batch_steps"] for r in curve) != s["steps"]:
            raise ValueError("Exposure mismatch")
        diagnostics = records(root / "58/limits.csv")
        edge = [
            float(r["edge_rms"])
            for r in diagnostics
            if int(r["noisy"]) and r["mapping"] == suffix
        ]
        early.append(
            dict(
                policy=name,
                steps_2ms=s["steps"],
                attempts=sum(r["attempts"] for r in curve),
                hits=sum(r["hits"] for r in curve),
                edge_noise_rms=float(np.mean(edge)),
                seconds=s["elapsed_s"],
                peak_mm=tests[-1]["physical_prefix_peak_mm"],
                valid_ticks=tests[-1]["uninterrupted_ticks"],
                extra_ticks=sum(
                    int(r["extra_ticks"]) for r in diagnostics if r["mapping"] == suffix
                ),
            )
        )
        print(
            name,
            "attempts",
            sum(r["attempts"] for r in curve),
            "hits",
            sum(r["hits"] for r in curve),
            "depth",
            tests[-1]["physical_prefix_peak_mm"],
            "edge",
            np.mean(edge),
        )
    write_csv(out / "study58-exploration.csv", early)
    for suffix, role in (
        ("react4", "react"),
        ("predict4", "predict"),
        ("predict11", "p11"),
        ("sense", "sense"),
        ("dyn", "dyn"),
        ("v1", "v1"),
    ):
        compare("59-" + suffix, "59/control-" + role, 8001, 8, 0.0001, False)
    for suffix in ("dyn", "v1"):
        compare("59-" + suffix, "59/stress-" + suffix, 8111, 8, 0.001, False)
    for suffix in ("predict4", "v1react"):
        compare("59-" + suffix, "59/holdout-" + suffix, 9201, 16, 0.001)
    for run in sorted(
        [*root.glob("59-*/summary.json"), *root.glob("62-*/summary.json")]
    ):
        c, s, _, tests = checked(run.parent)
        o = c["options"]
        # Early variants were fitted before visit aggregation was enabled.
        if bool(o.get("visits")) != bool(s.get("visit_steps", 0)):
            raise ValueError("Visit source and training budget disagree")
        summary.append(
            dict(
                policy=run.parent.name,
                mode=o["mode"],
                scale=o["scale"],
                seed=o["seed"],
                response=int(not o["no_feedback"] and o["mode"] != "nominal"),
                visits=o["use"] if o.get("visits") else "none",
                branch_steps_2ms=s["plan_steps"]
                + s["probe_steps"]
                + s.get("visit_steps", 0),
                elapsed_s=round(s["elapsed_s"], 3),
                **{
                    k: tests[-1][k]
                    for k in (
                        "success",
                        "physical_prefix_peak_mm",
                        "uninterrupted_ticks",
                        "first_failure",
                    )
                },
            )
        )
    write_csv(out / "study59-ablations.csv", summary)
    rows = []
    for name in ("62-tick", "62-hold"):
        compare(name, "62/verify-" + name + "-10301", 10301, 32, 0.0015)
    for name in ("59-v1", "62-tick", "62-hold"):
        compare(name, "62/verify-" + name + "-11501", 11501, 32, 0.0015)
    for name in ("62-holds19", "62-holds42"):
        compare(name, "63/panel-" + name, 12501, 32, 0.0015)
    for group, suffix in (
        ("60", ""),
        ("60", "s19"),
        ("60", "s42"),
        ("61", ""),
        ("63", ""),
    ):
        prior = "62-hold" if group == "63" else "59-v1" + suffix
        sets = [
            checked(root / (group + "-" + kind + suffix)) for kind in ("task", "mimic")
        ]
        validate_pair(*sets)

        def audit(name):
            if group == "60":
                return compare(name, "59/holdout-" + name[3:], 9201, 16, 0.001)
            if group == "63":
                return compare(name, "63/panel-" + name, 12501, 32, 0.0015)
            return compare(name, "61/verify-" + name, 10301, 32, 0.0015)

        control = audit(prior)
        for kind, (c, s, curve, tests) in zip(("task", "mimic"), sets, strict=True):
            name = group + "-" + kind + suffix
            if c["inputs"]["parent"] != read(root / prior / "summary.json")["policy"]:
                raise ValueError("Unexpected initial network")
            after = audit(name)
            rows.append(
                dict(
                    policy=name,
                    parent=prior,
                    seed=c["options"]["seed"],
                    sigma=c["options"]["sigma"],
                    steps_2ms=s["steps"],
                    accepted=s["accepted"],
                    training_hits=sum(r["hits"] for r in curve),
                    completed=sum(r["completed"] for r in curve),
                    budget_cuts=sum(r["cut"] for r in curve),
                    success=int(tests[-1]["success"]),
                    peak_mm=round(float(tests[-1]["physical_prefix_peak_mm"]), 5),
                    hold_abs_mm=round(float(tests[-1]["hold_abs_mm"]), 5),
                    start_hits=sum(control),
                    final_hits=sum(after),
                    n=len(control),
                    gained=sum(b > a for a, b in zip(control, after, strict=True)),
                    lost=sum(b < a for a, b in zip(control, after, strict=True)),
                    elapsed_s=round(s["elapsed_s"], 3),
                    **{k + "_s": round(v, 3) for k, v in s["timing"].items()},
                )
            )
            for r in curve:
                curves.append(
                    dict(
                        policy=name,
                        **{
                            k: r[k]
                            for k in (
                                "update",
                                "steps",
                                "hits",
                                "completed",
                                "cut",
                                "mean_peak_mm",
                                "mean_return",
                                "initial_kl",
                                "kl",
                                "command_rms",
                                "post_value_loss",
                                "sample_s",
                                "ppo_s",
                                "elapsed_s",
                            )
                        },
                    )
                )
    write_csv(out / "study60-ppo.csv", rows)
    write_csv(out / "study60-updates.csv", curves)
    write_csv(out / "study60-checks.csv", checks)
    native = []
    for name in ("62-hold", "62-holds19", "62-holds42", "63-task", "63-mimic"):
        row = records(root / "63" / ("panel-" + name) / "evaluation.csv")[0]
        original = records(root / name / "evaluation.csv")[-1]
        # The scoring goal is an integer in check and a float in PPO.
        if float(row["goal_mm"]) != 400 or float(original["goal_mm"]) != 400:
            raise ValueError(f"Different target at {name}")
        if any(
            row[k] != v
            for k, v in original.items()
            if k not in ("update", "wall_s", "goal_mm")
        ):
            raise ValueError(f"Standalone evaluation changed for {name}")
        native.append(dict(policy=name, **row))
    write_csv(out / "study62-native.csv", native)
    return rows, checks


def plot(root, out, checks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        (
            n
            for n in [
                "Hiragino Sans GB",
                "Noto Sans CJK SC",
                "Microsoft YaHei",
                "SimHei",
            ]
            if n in available
        ),
        None,
    )
    if not family:
        raise RuntimeError("A CJK font is required for plotting")
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": 11,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": "#112d42",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), dpi=150)
    fig.subplots_adjust(
        left=0.082, right=0.963, bottom=0.105, top=0.815, wspace=0.25, hspace=0.54
    )
    fig.text(0.046, 0.94, "标准人体从站立下蹲，再回到站姿", size=19, weight="bold")
    fig.text(
        0.046,
        0.89,
        "跟距 350 mm   /   354 路肌肉   /   2 ms 积分   /   独立原生 MuJoCo 复验",
        color="#4b6576",
    )
    navy, teal, orange = "#24507b", "#008476", "#c45e23"
    with np.load(root / "62-hold/native.npz", allow_pickle=False) as f:
        depth = f["metrics"][:, 2]
        joints = f["joints"]
    t = np.arange(1, len(depth) + 1) / 100
    a, b, c, d = axes.ravel()
    for ax in axes.ravel():
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e5ebef", lw=0.9)
        ax.tick_params(colors="#3e5969", length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_color("#b4c3ca")
    for ax in (a, b):
        ax.set_xlim(0, 4.61)
        ax.set_xticks([0, 1, 2, 3, 4, 4.61])
        ax.axvspan(4.11, 4.61, color="#d6f1eb")
        ax.set_xlabel("动作时间（秒）")
    a.set_title("重心下降量（mm）", loc="left", pad=12)
    a.set_ylim(455, -26)
    a.plot(t, depth, color=teal, lw=2.8)
    a.axhline(400, color=navy, ls="--", lw=1)
    i = depth.argmax()
    a.scatter(t[i], depth[i], s=28, color=orange, zorder=4)
    a.text(2, 320, f"{depth[i]:.2f} mm", ha="center", color=orange, weight="bold")
    a.text(4.35, 155, "回站\n保持", ha="center", color=teal)
    b.set_title("下肢关节角（左右平均，度）", loc="left", pad=12)
    for k, (name, color) in enumerate(
        [("髋屈", navy), ("膝屈", teal), ("踝背屈", orange)]
    ):
        b.plot(t, joints[:, k::3].mean(axis=1), label=name, color=color, lw=2.2)
    b.legend(
        ncol=3, frameon=False, loc="upper right", handlelength=1.2, columnspacing=1
    )
    b.set_ylim(-5, 155)
    c.set_title("直接 PPO 的去噪复验深度（mm）", loc="left", pad=12)
    for variant, label, color in [
        ("logit", "原映射", navy),
        ("tangent", "扩大边界探索", orange),
    ]:
        scores = records(root / ("58-" + variant) / "evaluation.csv")
        c.plot(
            [int(x["update"]) for x in scores],
            [float(x["physical_prefix_peak_mm"]) for x in scores],
            color=color,
            label=label,
            marker="o",
            lw=2,
        )
    c.set_xticks([0, 4, 8, 16, 24])
    c.set_ylim(0, 435)
    c.axhline(400, ls="--", color=teal)
    c.text(0, 358, "400 mm 目标", color=teal)
    c.legend(frameon=False, loc="center right")
    c.set_xlabel("PPO 更新轮次")
    d.set_title("连续指令误差下完成蹲起的次数", loc="left", pad=12)
    lookup = {r["policy"]: r for r in checks if r["first_seed"] == 11501}
    values = [lookup[k]["closed_loop"] for k in ("59-v1", "62-tick", "62-hold")]
    d.bar(range(3), values, color=[navy, "#5498a4", teal], width=0.55)
    for j, h in enumerate(values):
        d.text(j, h + 1, f"{h}/32", ha="center", weight="bold")
    d.set_xticks(
        [0, 1, 2], ["一批纠错", "再补一批\n10 ms 采样", "再补一批\n40 ms 采样"]
    )
    d.set_ylim(0, 37)
    d.set_yticks([0, 8, 16, 24, 32])
    fig.text(
        0.046,
        0.026,
        "上图为正常蹲起。右下图使用同一批未参与训练的误差序列，每 40 ms 更换一次，标准差 0.0015。采样标签表示收集纠错数据时的误差间隔。",
        fontsize=9,
        color="#455f71",
    )
    fig.savefig(out / "study62.png", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    rows, checks = export(args.root, args.out)
    if args.plot:
        plot(args.root, args.out, checks)
    for row in rows:
        print(
            row["policy"],
            row["training_hits"],
            row["completed"],
            row["budget_cuts"],
            row["start_hits"],
            row["final_hits"],
            row["n"],
        )


if __name__ == "__main__":
    main()
