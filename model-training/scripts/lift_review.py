"""Read-only CPU 137 reproduction check, Python standard library only."""

import csv
import math
import sys
from itertools import product
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v137"
VARIANTS = ("high_bar", "low_bar", "bench", "conventional", "sumo")


def read(root, key):
    with (root / (key + ".csv")).open(encoding="utf8", newline="") as fp:
        return list(csv.DictReader(fp))


def same(base, rows):
    if len(base) != len(rows):
        raise ValueError("row count")
    for ref, res in zip(base, rows):
        if ref.keys() != res.keys():
            raise ValueError("columns")
        for k, x in ref.items():
            if x == res[k] and x.lower() not in ("nan", "inf", "-inf"):
                continue
            if not math.isclose(float(x), float(res[k]), abs_tol=1e-7, rel_tol=1e-6):
                raise ValueError((k, x, res[k]))


def review(root):
    data = {}
    for key in ("station", "geometry", "drops"):
        data[key] = read(root, key)
        same(read(BASE, key), data[key])
    geometry = data["geometry"]
    if [r["variant"] for r in geometry] != list(VARIANTS) or len(
        {r["layout"] for r in geometry}
    ) != 1:
        raise ValueError("layout")
    for row in geometry:
        if int(row["digits"]) != 10 or float(row["arm_margin_deg"]) <= 0:
            raise ValueError("grasp")
        if row["variant"].endswith("_bar"):
            if any(abs(float(row[s + "_blade_bar_mm"])) > 1e-5 for s in "rl"):
                raise ValueError("back")
        else:
            if any(
                abs(float(row[s + "_" + part + "_mm"])) > 1e-5
                for s in "rl"
                for part in ("rear", "front")
            ):
                raise ValueError("feet")
    if len(data["station"]) != 6:
        raise ValueError("fixture count")
    for row in data["station"]:
        if row["case"] == "block_release":
            if (
                float(row["air_max_N"]) != 0
                or int(row["air_steps"]) <= 0
                or float(row["human_on_bar"]) != 0
            ):
                raise ValueError("blocks")
        elif (
            row["case"] != "10kg_bench_witness"
            or abs(float(row["bench_on_human"]) - 98.1) > 0.05
        ):
            raise ValueError("bench")
    keys = set(
        product(VARIANTS, ("20", "5"), ("boundary", "interior"), ("0.5", "0.25"))
    )
    count = {"boundary": 0, "interior": 0}
    for row in data["drops"]:
        keys.remove(tuple(row[k] for k in ("variant", "kg", "mode", "dt_ms")))
        ok = int(row["window_ok"])
        if (
            ok != int(not row["axes"] and float(row["ms"]) == 10.0)
            or float(row["max_bar_error_Ns"]) > 1e-8
            or float(row["ms"]) != int(row["steps"]) * float(row["dt_ms"])
        ):
            raise ValueError(row)
        count[row["mode"]] += ok
    if keys or count != {"boundary": 4, "interior": 20}:
        raise ValueError("coverage")
    print(
        "CPU 137 | 5 poses | 40 drops | 10 ms | boundary 4/20 | interior 20/20 | no training authorization"
    )


if __name__ == "__main__":
    review(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
