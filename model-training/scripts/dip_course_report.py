"""Audit PPO step accounting and export the fixed, noise-free learning curve."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from dip_course import HOLD, PROBES, PUSHES


def aggregate(folder):
    last = adam = trained = decisions = covered = attempted = prefixes = 0
    rows = []
    for line in (folder / "curve.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["before"] != last or len(rows) != r["index"]:
            raise ValueError("discontinuous training log")
        panel = {(e["depth"], e["force"]): e for e in r["tests"]}
        if set(panel) != {(d, f) for d in PROBES for f in PUSHES} or len(panel) != len(
            r["tests"]
        ):
            raise ValueError("probe panel")
        row = {
            "round": r["index"],
            "frames": last,
            "stage_mm": r["stage"],
            "decisions": decisions,
            "distinct": covered,
            "attempted": attempted,
            "prefixes": prefixes,
            "updates": adam,
        }
        row["clean_max"] = max(
            [d for d in PROBES if panel[d, 0]["kind"] == "win"] or [0]
        )
        row["wins"] = sum(e["kind"] == "win" for e in panel.values())
        row["push40"] = sum(panel[40, f]["kind"] == "win" for f in PUSHES if f)
        row["risk"] = sum(e["kind"] in ("solver", "range") for e in panel.values())
        for d in PROBES:
            row[f"peak{d}"] = panel[d, 0]["peak"]
            row[f"result{d}"] = panel[d, 0]["kind"]
        rows.append(row)
        if r["total"] == last:
            continue
        batch = json.loads((folder / f"batch-{r['index']}.json").read_text())
        trained += sum(
            e["decisions"] * HOLD
            if e["kind"] == "solver"
            else e["frames"] - (e["kind"] == "range")
            for e in batch
        )
        delta = r["optimizer"] - adam
        if (
            trained != r["total"]
            or r["decisions"] != sum(e["decisions"] for e in batch)
            or delta < 0
        ):
            raise ValueError("invalid training counters")
        covered += min(r["decisions"], delta * 1024)
        adam = r["optimizer"]
        decisions += r["decisions"]
        attempted += r["attempted"]
        prefixes += r["prefixes"]
        last = trained
    return rows


def render(rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(3, 1, figsize=(10, 7.8), sharex=True, layout="constrained")
    time = np.array([r["frames"] for r in rows]) / 1e6
    for ax, keys, title in zip(
        axes,
        [
            [("stage_mm", "Training target"), ("clean_max", "Deepest recovered test")],
            [("wins", "All 45 conditions"), ("push40", "40 mm with push (4)")],
            [("peak40", "40 mm"), ("peak120", "120 mm"), ("peak321", "321 mm")],
        ],
        [
            "Curriculum and recovery (mm)",
            "Successful trials (count)",
            "Peak descent, including failures (mm)",
        ],
        strict=True,
    ):
        for (key, label), c in zip(keys, ("#0f7379", "#d35938", "#64428a")):
            ax.plot(
                time, [r[key] for r in rows], color=c, lw=1.7, marker=".", label=label
            )
        ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper left")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(0, max(1, ax.get_ylim()[1]) * 1.32)
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.set_title(title, loc="left", fontsize=11)
        if time.max() >= 1:
            ax.axvline(1, color="#68839a", ls=":", zorder=0)
    axes[-1].set_xlabel("Accepted training control frames (million)")
    fig.suptitle(
        "MotionLab   /   A800 residual PPO   •   deterministic evaluations", fontsize=15
    )
    fig.savefig(path, dpi=170)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    rows = aggregate(args.folder)
    with args.output.with_suffix(".csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    render(rows, args.output.with_suffix(".png"))
