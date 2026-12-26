"""Reconstruct free rod motion from exported force samples and compare matched starts."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from native_report import save
from trc_combined_report import FRAMES, read


def sample(folder, kg):
    data = read(folder, f"body_{kg}")
    history = read(folder, f"history_{kg}")
    if [int(a["frame"]) for a in data] != list(FRAMES) or len(history) != 1000:
        raise ValueError("coverage")
    metrics = []
    traces = []
    for z in data:
        rows = [t for t in history if t["frame"] == z["frame"]]
        if (
            [int(t["tick"]) for t in rows] != list(range(1, 201))
            or int(z["mass"]) != kg
            or z["terminal"] != "False"
            or z["truncated"] != "True"
            or z["reason"]
            or z["other"]
            or int(z["ticks"]) != 200
        ):
            raise ValueError("episode")
        F = np.array([[float(a[k]) for k in ("l", "r", "back")] for a in rows])
        dz = np.array([float(a["bar_mm"]) for a in rows])
        overlap = np.array([float(a["overlap_mm"]) for a in rows])
        mean = [float(z[k + "_actual_N"]) for k in ("l", "r", "back")]
        planned = [float(z[k + "_plan_N"]) for k in ("l", "r", "back")]
        if not np.isfinite(np.r_[F.ravel(), dz, overlap, mean, planned]).all():
            raise ValueError("numeric")
        if (
            abs(sum(planned) - kg * 9.81) > 1e-5
            or max(abs(F.mean(0) - mean)) > 1e-5
            or abs(dz[-1] - float(z["bar_mm"])) > 1e-7
        ):
            raise ValueError("force closure")
        if (
            max(float(z[k]) for k in ("max_joint_Nm", "max_root_error", "qp_residual"))
            > 1e-6
            or float(z["remote_mm"]) != 0
            or float(z["error_Ns"]) > 1e-8
        ):
            raise ValueError("reaction")
        velocity = np.cumsum(F.sum(1) / kg - 9.81) * 0.0005
        position = np.cumsum(velocity) * 0.5
        err = max(abs(position - dz))
        count = sum(t["together"] == "True" for t in rows)
        if (
            err > 1e-5
            or count != int(z["together"])
            or abs(max(overlap) - float(z["peak_depth_mm"])) > 1e-6
        ):
            raise ValueError("reconstruction")
        metrics.append(
            {
                "frame": z["frame"],
                "kg": kg,
                "duration_ms": 100,
                "all_ms": count / 2,
                "position_error_mm": err,
                "bar_mm": dz[-1],
                "vertical_end_m_s": velocity[-1],
                "support_fraction": F.sum(1).mean() / (kg * 9.81),
                "peak_overlap_mm": max(overlap),
            }
        )
        traces.append(np.c_[dz, F.sum(1) / (kg * 9.81), F])
    return np.array(traces), metrics


def plot(folder):
    plt.rcParams.update({"svg.hashsalt": "whole135", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    records = []
    t = np.arange(1, 201) / 2
    for i, kg in enumerate((5, 20)):
        traces, metrics = sample(folder, kg)
        records.extend(metrics)
        ax = axes[0, i]
        ax.set_title(f"{kg} kg     /     five starts", weight="bold")
        vals = traces[:, :, 0]
        ax.fill_between(t, vals.min(0), vals.max(0), color="#89b8b2", alpha=0.55)
        ax.plot(t, vals.mean(0), color="#006a65", lw=2)
        ax.set_ylim(-3.6, 0.2)
        ax = axes[1, i]
        for j, label, col in [
            (4, "Upper back", "#00796d"),
            (2, "Hands (sum)", "#b54025"),
            (1, "Net support", "#354d96"),
        ]:
            val = traces[:, :, j]
            if j == 2:
                val = val + traces[:, :, 3]
            if j == 1:
                val = val * kg * 9.81
            ax.plot(t, val.mean(0), color=col, lw=1.6, label=label)
        ax.axhline(kg * 9.81, color="#657382", lw=1, ls="--", label="Weight")
        ax.set_xlabel("Elapsed time (ms)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.21)
        ax.set_xlim(0, 100)
    axes[0, 0].set_ylabel("Bar height change (mm)")
    axes[1, 0].set_ylabel("Vertical force on bar (N)")
    fig.suptitle(
        "Free rod after whole-body recruitment    /    428 muscle channels",
        weight="bold",
    )
    fig.legend(
        *axes[1, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(folder / "forces.svg", metadata={"Date": None})
    plt.close(fig)
    save(folder, "reconstruction", records)


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
