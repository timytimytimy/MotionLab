"""Paired analysis at unchanged pose, rod, timestep, mask and stop rules."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from native_report import save
from trc_combined_report import FRAMES, read


def pairs(old, folder):
    for kg in [5, 20]:
        before = read(old, f"extended_surface_{kg}")
        after = read(folder, f"surface_{kg}")
        if len(before) != 10 or len(after) != 10:
            raise ValueError("paired coverage")
        order = [(str(f), str(c)) for f in FRAMES for c in [30, 60]]
        for a, b, pair in zip(before, after, order, strict=True):
            for z in (a, b):
                if (
                    (z["frame"], z["chart"]) != pair
                    or z["level"] != "4"
                    or int(z["mass"]) != kg
                ):
                    raise ValueError("pair mismatch")
                if (
                    float(z["remote_mm"]) != 0
                    or z["other"]
                    or not 0 <= float(z["error_Ns"]) < 1e-8
                ):
                    raise ValueError("force")
                if (
                    not 0 < int(z["ticks"]) <= 200
                    or z["terminal"] != str(bool(z["reason"]))
                    or z["truncated"] != str(not z["reason"] and int(z["ticks"]) == 200)
                ):
                    raise ValueError("invalid end")
            residual = float(b["upper_after_Nm"])
            if not abs(residual - float(b["dual_Nm"])) < 1e-6:
                raise ValueError("dual")
            yield {
                "mass": kg,
                "frame": pair[0],
                "chart": pair[1],
                "old_ms": int(a["ticks"]) / 2,
                "new_ms": int(b["ticks"]) / 2,
                "old_contact_ms": int(a["together"]) / 2,
                "new_contact_ms": int(b["together"]) / 2,
                "before_Nm": float(b["upper_before_Nm"]),
                "after_Nm": residual,
                "stop": b["reason"],
            }


def plot(old, folder):
    trials = list(pairs(old, folder))
    save(folder, "paired", trials)
    plt.rcParams.update({"svg.hashsalt": "recruit134", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, kg in zip(axes, [5, 20], strict=True):
        rows = sorted(
            [x for x in trials if x["mass"] == kg],
            key=lambda z: (z["chart"], int(z["frame"])),
        )
        y = np.arange(len(rows))
        for j, (k, title, c) in enumerate(
            [
                ("old_ms", "Unloaded activation", "#8b9ba8"),
                ("new_ms", "Recomputed activation", "#006e70"),
            ]
        ):
            ax.barh(
                y + (j - 0.5) * 0.37,
                [z[k] for z in rows],
                height=0.34,
                label=title,
                color=c,
            )
        ax.set_yticks(y, [f"{z['chart']}°   /   {z['frame']}" for z in rows])
        ax.set_title(f"{kg} kg")
        ax.set_xlim(0, 100)
        ax.set_xlabel("Elapsed time (ms)")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Shoulder chart / start frame")
    fig.suptitle("Time to first domain exit or 100 ms horizon", fontweight="bold")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(folder / "paired.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plot(*map(Path, sys.argv[1:]))
