"""Verify native free responses before releasing aggregate traces."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_rig import FRAMES


def read(path, ms):
    with path.open() as fp:
        rows = [
            {k: float(v) if k != "axes" else v for k, v in x.items()}
            for x in csv.DictReader(fp)
        ]
    n = int(100 / ms)
    if [(r["frame"], r["ms"], r["tick"]) for r in rows] != [
        (f, ms, i + 1) for f in FRAMES for i in range(n)
    ]:
        raise ValueError("incomplete or unordered")
    if not all(
        np.isfinite([v for k, v in r.items() if k != "axes"]).all() for r in rows
    ):
        raise ValueError("nonfinite")
    return rows


def report(root, dest, reference):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"svg.hashsalt": "trc130", "font.size": 10})
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.1))
    summary = []
    trace = []
    for ms in [1, 0.5, 0.25]:
        name = f"dynamic_{ms}.csv"
        rows = read(root / name, ms)
        if ms == 0.5:
            ref = read(reference / name, ms)
            check = []
            for key in rows[0]:
                if key == "axes":
                    if any(x[key] != y[key] for x, y in zip(rows, ref, strict=True)):
                        raise ValueError("axis mismatch")
                    continue
                err = max(abs(x[key] - y[key]) for x, y in zip(rows, ref, strict=True))
                if err > 1e-6:
                    raise ValueError(key)
                check.append(
                    {"field": key, "ticks": len(rows), "max_abs_difference": err}
                )
            save(dest, "direct", check)
        for j, f in enumerate(FRAMES):
            part = [r for r in rows if r["frame"] == f]

            def series(k, part=part):
                return [r[k] for r in part]

            summary.append(
                {
                    "frame": f,
                    "ms": ms,
                    "ticks": len(part),
                    "end_root_mm": part[-1]["root_mm"],
                    "min_support_N": min(series("support_N")),
                    "max_curve_mm": max(series("curve_mm")),
                    "max_curve_deg": max(series("curve_deg")),
                    "max_power_error_W": max(series("power_error_W")),
                    "outside_ticks": sum(x > 0 for x in series("outside")),
                    "axes": " ".join(sorted(set(" ".join(series("axes")).split()))),
                }
            )
            if ms == 0.5:
                trace.extend(part[19::20])
                for a, key in zip(ax, ["root_mm", "curve_mm"]):
                    a.plot(
                        np.array(series("tick")) * ms,
                        series(key),
                        label=f"Rep {j + 1}",
                        lw=2,
                    )
    save(dest, "dynamic", summary)
    save(dest, "trace", trace)
    for a, title in zip(
        ax, ["Pelvis height change (mm)", "Coupling error before step (mm)"]
    ):
        a.set(title=title, xlabel="Elapsed time (ms)", xlim=(0, 100))
        a.spines[["top", "right"]].set_visible(False)
        a.grid(alpha=0.22)
    for line in ax[1].lines:
        line.set_xdata(line.get_xdata() - 0.5)
    fig.suptitle(
        "Free response  /  428 channels at fixed activation  /  0.5 ms",
        fontweight="bold",
    )
    fig.legend(
        *ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, frameon=False
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(dest / "reset.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
