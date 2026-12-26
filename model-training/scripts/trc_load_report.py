"""Verify load/off controls and plot the measured response of the two proxy cylinders."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_rig import FRAMES


def summarize(folder, mass):
    with (folder / f"load_{mass}.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    if [(int(z["frame"]), float(z["launch"]), int(z["window"])) for z in rows] != [
        (f, v, k) for f in FRAMES for v in [0, 0.5] for k in range(1, 11)
    ]:
        raise ValueError("coverage")
    for z in rows:
        numbers = [
            float(v)
            for k, v in z.items()
            if k not in ("parts", "reason", "terminated", "truncated")
        ]
        if (
            not np.isfinite(numbers).all()
            or float(z["mass"]) != mass
            or int(z["ticks"]) != 20
            or z["terminated"] != "False"
            or z["truncated"] != str(z["window"] == "10")
            or float(z["error_Ns"]) > 1e-8
        ):
            raise ValueError("numeric or boundary")
        if float(z["launch"]):
            n = int(z["window"]) * 20
            ballistic = 1000 * (n * 0.0005 * 0.5 - 9.81 * 0.0005**2 * n * (n + 1) / 2)
            if (
                z["parts"]
                or float(z["load_Ns"]) != 0
                or abs(float(z["bar_mm"]) - ballistic) > 1e-6
            ):
                raise ValueError("flight")
        elif not z["parts"] or set(z["parts"].split()) - {"scapula_l", "scapula_r"}:
            raise ValueError("unexpected support")
    real = np.array(
        [
            [
                float(z[k])
                for k in [
                    "load_Ns",
                    "bar_mm",
                    "root_mm",
                    "min_rear_N",
                    "peak_depth_mm",
                    "end_cross_mm",
                    "max_positive_gap_mm",
                    "error_Ns",
                ]
            ]
            for z in rows
            if float(z["launch"]) == 0
        ]
    ).reshape(5, 10, -1)
    return real


def plot(folder):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "load133", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    rows = []
    for mass, color in [(5, "#087f76"), (20, "#bf5813")]:
        data = summarize(folder, mass)
        for f, trial in zip(FRAMES, data, strict=True):
            rows.append(
                {
                    "frame": f,
                    "mass": mass,
                    "support_fraction": sum(trial[:, 0]) / (mass * 9.81 * 0.1),
                    "bar_mm": trial[-1, 1],
                    "root_mm": trial[-1, 2],
                    "min_rear_N": min(trial[:, 3]),
                    "peak_overlap_mm": max(trial[:, 4]),
                    "min_cross_mm": min(trial[:, 5]),
                    "peak_positive_gap_mm": max(trial[:, 6]),
                    "max_error_Ns": max(trial[:, 7]),
                }
            )
        for ax, z in zip(
            axes,
            [100 * data[:, :, 0] / (0.01 * 9.81 * mass), data[:, :, 1]],
            strict=True,
        ):
            t = np.arange(10, 101, 10)
            ax.plot(
                t, z.mean(0), color=color, lw=2, marker="o", ms=3, label=f"{mass} kg"
            )
            ax.fill_between(t, z.min(0), z.max(0), color=color, alpha=0.2)
    for ax, label in zip(
        axes,
        ["Vertical support / weight (%)", "Change in bar height (mm)"],
        strict=True,
    ):
        ax.set(xlabel="Elapsed time (ms)", ylabel=label)
        ax.grid(alpha=0.18)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].axhline(100, ls="--", color="#667788", lw=1)
    fig.suptitle(
        "Free bar on scapula proxies  /  five starts  /  mean and range",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(folder / "load.svg", metadata={"Date": None})
    plt.close(fig)
    save(folder, "loads", rows)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    with (source / "bones.csv").open() as fp:
        bones = list(csv.DictReader(fp))
    if (
        len(bones) != 90
        or len({(r["frame"], r["body"], r["mesh"]) for r in bones}) != 90
        or any(r["intersects"] != "False" for r in bones)
    ):
        raise ValueError("bone intersection or coverage")
    for f in FRAMES:
        subset = [r for r in bones if int(r["frame"]) == f]
        if len(subset) != 18 or not {"scapula_l", "scapula_r"}.issubset(
            r["body"] for r in subset
        ):
            raise ValueError("missing frame")
    plot(source)
