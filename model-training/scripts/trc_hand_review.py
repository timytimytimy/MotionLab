"""Reconcile the scoped diagnostics with their published baseline, without a physics install."""

import argparse
import csv
import math
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "handbook/cpu-v136"
FRAMES = [240, 654, 1080, 1496, 1911]


def require(test, label):
    if not test:
        raise ValueError(label)


def load(folder, name, kg, levels=False):
    with (folder / (name + ".csv")).open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    expected = [(f, level) for f in FRAMES for level in ([0, 1] if levels else [-1])]
    require(
        [(int(x["frame"]), int(x.get("level", -1))) for x in rows] == expected, name
    )
    for row in rows:
        require(int(row["kg"]) == kg, name)
        for key, v in row.items():
            if key not in ("reason", "witness", "admit"):
                require(math.isfinite(float(v)), (key, v))
    return rows


def check(folder, reference=REFERENCE):
    for kg in (5, 20):
        summary = load(folder, f"interior_balance_{kg}", kg)
        require(
            all(
                x["admit"] == "True"
                and int(x["sites"]) == 12
                and 0 <= float(x["residual"]) <= 1e-6
                and float(x["inner_Nm"]) == 0
                for x in summary
            ),
            "static",
        )
        with (folder / f"interior_mesh_{kg}.csv").open(
            encoding="utf-8", newline=""
        ) as fp:
            mesh = list(csv.DictReader(fp))
        require(
            [(int(x["frame"]), x["side"], x["mode"]) for x in mesh]
            == [
                (f, s, variant)
                for f in FRAMES
                for s in "lr"
                for variant in ("baseline", "ordered")
            ],
            "mesh inventory",
        )
        for x in mesh:
            require(
                int(x["kg"]) == kg
                and int(x["mesh_pairs"]) == 90
                and int(x["hits"]) == int(x["crossings"]) == 0
                and float(x["rod_lower_mm"]) > 0
                and float(x["min_clear_mm"]) > 0,
                "initial mesh",
            )
            if x["mode"] == "ordered":
                require(
                    int(x["bad"]) == 0
                    and float(x["tip_spacing_mm"]) > 0
                    and abs(float(x["gap_mm"])) <= 1e-6,
                    "digit order",
                )
        for mode in ["trial", "burst"] if kg == 20 else ["trial"]:
            pair = []
            for step in [500, 250] if mode == "trial" else [250]:
                name = f"{mode}_{kg}_{step}"
                data = load(folder, name, kg)
                base = load(reference, name, kg)
                for a, b in zip(data, base):
                    elapsed = float(a["duration_ms"])
                    require(
                        float(a["dt_ms"]) == step / 1000
                        and a["reason"] == b["reason"]
                        and elapsed == float(b["duration_ms"]),
                        (mode, a["frame"], "stop"),
                    )
                    require(
                        0 < elapsed <= 250 and (elapsed == 250 or a["reason"]), "length"
                    )
                    require(
                        float(a["remote_mm"]) == 0
                        and abs(float(a["together_ms"]) - (elapsed - step / 1000))
                        <= 1e-8
                        and float(a["tip_spacing_mm"]) > 0
                        and float(a["min_rear_N"]) > 0
                        and int(a["mesh_hits"]) == 0
                        and int(a["mesh_samples"]) == 2 * math.ceil(elapsed / 10)
                        and float(a["bone_clear_mm"]) > 0
                        and float(a["bone_rod_lower_mm"]) > 0
                        and 0 <= float(a["solver_error"]) <= 1e-6
                        and 0 <= float(a["bar_error_Ns"]) <= 1e-8,
                        (a["frame"], "support"),
                    )
                    for k in ("bar_mm", "depth_mm", "together_ms", "worst_relative_mm"):
                        require(abs(float(a[k]) - float(b[k])) <= 1e-5, (k, a["frame"]))
                pair.append(data)
                print(
                    f"{kg} kg {mode} {step} us: {sum(not z['reason'] for z in data)}/5 full windows"
                )
            if mode == "trial":
                require(
                    [r["reason"] for r in pair[0]] == [r["reason"] for r in pair[1]],
                    "step dependence",
                )
    data = load(folder, "pulse_20", 20, True)
    base = load(reference, "pulse_20", 20, True)
    for a, b in zip(data, base):
        require(
            a["reason"] == b["reason"]
            and float(a["ms"]) == float(b["ms"])
            and float(a["remote_mm"]) == 0
            and abs(float(a["bar_mm"]) - float(b["bar_mm"])) <= 1e-5,
            "pulse",
        )
    require(
        all(float(z["ms"]) == 250 and not z["reason"] for z in data[1::2]),
        "pulse duration",
    )
    for low, high in zip(data[::2], data[1::2]):
        for s in ("l", "r"):
            require(float(high[s + "_20_deg"]) > float(low[s + "_20_deg"]), "response")
    print("Matched development diagnostics only. No RL approval.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=REFERENCE)
    check(parser.parse_args().folder)
