"""Reconcile all trials with the previously unmodified forward integrator."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_report import FRAMES, read


def compare(folder, base, dest):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "cpu132", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    records = []
    traces = []
    ref = read(base / "dynamic_0.5.csv", 0.5)
    for mode, ms in [
        ("none", 0.5),
        ("pair", 0.5),
        ("knees", 0.5),
        ("knees", 1),
        ("knees", 0.25),
    ]:
        rows = read(folder / f"{mode}_{ms}.csv", ms)
        if mode == "none":
            for key, atol in [
                ("root_mm", 1e-6),
                ("support_N", 1e-4),
                ("curve_mm", 1e-6),
                ("outside", 0),
            ]:
                np.testing.assert_allclose(
                    [r[key] for r in rows], [r[key] for r in ref], atol=atol, rtol=0
                )
        lines = []
        for frame in FRAMES:
            part = [r for r in rows if r["frame"] == frame]
            impulse = np.array([[r[f"d{k}_Ns"] for k in "xyz"] for r in part])
            end = part[-1]
            lines.append([0] + [r["root_mm"] for r in part])
            records.append(
                {
                    "mode": mode,
                    "frame": frame,
                    "ms": ms,
                    "ticks": len(part),
                    "end_mm": end["root_mm"],
                    "outside_ticks": sum(r["outside"] > 0 for r in part),
                    "min_support_N": min(r["support_N"] for r in part),
                    "max_curve_mm": max(r["curve_mm"] for r in part),
                    "max_curve_deg": max(r["curve_deg"] for r in part),
                    "max_inverse": max(r["inverse"] for r in part),
                    "max_power_W": max(r["power"] for r in part),
                    "net_error_Ns": np.linalg.norm(impulse.sum(0)),
                    "peak_error_Ns": np.linalg.norm(impulse, axis=1).max(),
                }
            )
            if ms == 0.5:
                traces.extend(
                    {
                        "mode": mode,
                        "frame": frame,
                        "time_ms": r["tick"] * ms,
                        "root_mm": r["root_mm"],
                        "support_N": r["support_N"],
                    }
                    for r in part[19::20]
                )
        if ms == 0.5:
            t = np.arange(len(lines[0])) * ms
            arr = np.array(lines)
            col, label = {
                "none": ("#b45309", "Baseline"),
                "pair": ("#4760ab", "Two translations"),
                "knees": ("#047857", "All 14 knee relations"),
            }[mode]
            axes[0].plot(t, arr.mean(0), color=col, lw=2, label=label)
            axes[0].fill_between(t, arr.min(0), arr.max(0), alpha=0.16, color=col)
            if mode == "knees":
                for i, y in enumerate(arr):
                    axes[1].plot(t, y, lw=2, label=f"Rep {i + 1}")
    for ax, title in zip(
        axes,
        ["Mean and range across five trials", "All 14 knee relations  /  enlarged"],
        strict=True,
    ):
        ax.set(
            title=title,
            xlabel="Elapsed time (ms)",
            ylabel="Pelvis height change (mm)",
            xlim=(0, 100),
        )
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.suptitle("Unloaded squat  /  fixed activation  /  0.5 ms", fontweight="bold")
    fig.tight_layout()
    fig.savefig(dest / "knees.svg", metadata={"Date": None})
    plt.close(fig)
    save(dest, "comparison", records)
    save(dest, "paths", traces)


if __name__ == "__main__":
    compare(*map(Path, sys.argv[1:]))
