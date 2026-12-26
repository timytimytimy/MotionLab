"""Verify matched trials and plot the duration of measured three-region forces."""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from native_report import save
from trc_rig import FRAMES


def read(folder, name):
    with (folder / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def matched(folder, mass):
    def key(z):
        return int(z["frame"]), int(z["chart"])

    short = read(folder, "inside_surface_" + str(mass))
    long = read(folder, "extended_surface_" + str(mass))
    traces = read(folder, "traces_" + str(mass))
    expected = [(f, c) for f in FRAMES for c in (30, 60)]
    if [key(z) for z in short if z["truncated"] == "True"] != expected or [
        key(z) for z in long
    ] != expected:
        raise ValueError("trial coverage")
    if len(traces) != sum(int(z["ticks"]) for z in long):
        raise ValueError("trace coverage")
    for row in long:
        f, c = key(row)
        seq = [z for z in traces if key(z) == (f, c)]
        n = int(row["ticks"])
        if [int(z["tick"]) for z in seq] != list(range(1, n + 1)) or not 20 <= n <= 200:
            raise ValueError("clock")
        if (
            float(row["remote_mm"]) != 0
            or float(row["error_Ns"]) > 1e-8
            or row["other"]
        ):
            raise ValueError("force")
        if row["terminal"] != str(bool(row["reason"])) or row["truncated"] != str(
            not row["reason"] and n == 200
        ):
            raise ValueError("termination")
        first = next(z for z in short if key(z) == (f, c))
        if abs(float(first["bar_mm"]) - float(seq[19]["bar_mm"])) > 1e-6:
            raise ValueError("prefix")
        together = [z["together"] == "True" for z in seq]
        if sum(together[:20]) != int(first["together"]) or sum(together) != int(
            row["together"]
        ):
            raise ValueError("contact")
        force = np.array([[float(z[k]) for k in ("l", "r", "back")] for z in seq])
        if not np.isfinite(force).all():
            raise ValueError("numeric")
        yield {
            "mass": mass,
            "frame": f,
            "chart": c,
            "elapsed_ms": n / 2,
            "simultaneous_ms": sum(together) / 2,
            "left_Ns": sum(force[:, 0]) * 0.0005,
            "right_Ns": sum(force[:, 1]) * 0.0005,
            "back_Ns": sum(force[:, 2]) * 0.0005,
            "bar_mm": row["bar_mm"],
            "reason": row["reason"],
        }


def plot(folder):
    plt.rcParams.update({"svg.hashsalt": "joint133", "font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True)
    rows = []
    for ax, mass in zip(axes, (5, 20), strict=True):
        trials = list(matched(folder, mass))
        trials.sort(key=lambda x: (x["chart"], x["frame"]))
        rows.extend(trials)
        y = np.arange(len(trials))
        ax.barh(
            y,
            [z["elapsed_ms"] for z in trials],
            height=0.72,
            color="#ccdce6",
            label="Simulated",
        )
        ax.barh(
            y,
            [z["simultaneous_ms"] for z in trials],
            height=0.40,
            color="#007c73",
            label="All three in contact",
        )
        ax.set_yticks(y, [f"{z['chart']}°   /   {z['frame']}" for z in trials])
        ax.axhline(4.5, color="white", lw=2)
        ax.set_title(f"{mass} kg")
        ax.set_xlabel("Cumulative time (ms)")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Shoulder chart / start frame")
    fig.suptitle(
        "Free bar  /  both hands and upper back  /  100 ms limit", fontweight="bold"
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(folder / "joint.svg", metadata={"Date": None})
    save(folder, "joint", rows)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
