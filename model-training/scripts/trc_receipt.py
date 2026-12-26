"""Cross-check all unloaded diagnostics. A complete receipt never authorizes training."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean

from trc_rig import FRAMES


def load(folder, name, keys, expected):
    with (folder / (name + ".csv")).open() as fp:
        rows = list(csv.DictReader(fp))
    if [tuple(r[k] for k in keys) for r in rows] != expected:
        raise ValueError(name + " identity or coverage")
    for row in rows:
        for key, v in row.items():
            if key in ["reason", "model_axes", "donor_axis", "mode"]:
                continue
            if key in ["identical", "identical_replay", "truncated", "terminated"]:
                if v not in ("True", "False"):
                    raise ValueError(key)
            elif not math.isfinite(float(v)):
                raise ValueError(key)
    return rows


def audit(folder):
    expected = [(str(f),) for f in FRAMES]
    grid = [
        (mode, str(f), str(ms))
        for mode, ms in [
            ("none", 0.5),
            ("pair", 0.5),
            ("knees", 0.5),
            ("knees", 1),
            ("knees", 0.25),
        ]
        for f in FRAMES
    ]
    rows = load(folder, "comparison", ["mode", "frame", "ms"], grid)
    for r in rows:
        if (
            float(r["ms"]) * int(r["ticks"]) != 100
            or max(float(r["max_inverse"]), float(r["max_power_W"])) > 1e-6
        ):
            raise ValueError("dynamics")
    pulse = load(
        folder,
        "pulse",
        ["frame", "ms"],
        [(str(f), str(ms)) for f in FRAMES for ms in (10, 20, 30)],
    )
    for p in pulse:
        if p["identical_replay"] != "True" or (
            p["ms"] == "20" and int(p["channels_changed"]) != 428
        ):
            raise ValueError("pulse")
    sessions = load(folder, "session", ["frame"], expected)
    for s, p in zip(sessions, pulse[2::3], strict=True):
        if (
            s["identical"] != "True"
            or s["channels"] != "428"
            or s["truncated"] == s["terminated"]
            or bool(s["reason"]) != (s["terminated"] == "True")
            or (s["terminated"] == "True") != (int(p["outside"]) > 0)
            or float(s["elapsed_ms"]) != 30
        ):
            raise ValueError("session")
    ends = {}
    for mode in ("knees", "trunk"):
        trials = load(folder, "boundary_" + mode, ["frame"], expected)
        for t in trials:
            if (
                not 0 < int(t["end_ms"]) <= 500
                or bool(t["model_axes"] or t["donor_axis"])
                != (t["terminated"] == "True")
                or (t["terminated"] == "False" and t["end_ms"] != "500")
            ):
                raise ValueError("end")
        ends[mode] = sum(t["terminated"] == "True" for t in trials)

    def drift(mode):
        return mean(
            abs(float(r["end_mm"]))
            for r in rows
            if r["ms"] == "0.5" and r["mode"] == mode
        )

    knee = [r for r in rows if r["mode"] == "knees"]
    return {
        "training_authorized": False,
        "scope": "unloaded_development_only",
        "short_ticks": sum(int(r["ticks"]) for r in rows),
        "short_knee_trials_without_range_exit": sum(
            int(r["outside_ticks"]) == 0 for r in knee
        ),
        "mean_abs_mm_at_100ms": {m: drift(m) for m in ["none", "pair", "knees"]},
        "long_terminations": ends,
        "pulse_terminations": sum(r["terminated"] == "True" for r in sessions),
    }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    (folder / "receipt.json").write_text(
        json.dumps(audit(folder), indent=2, allow_nan=False) + "\n"
    )
