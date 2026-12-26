"""Check the recorded load transfer using only Python's standard library."""

import csv
import math
import sys
from itertools import product
from pathlib import Path

from lift_review import VARIANTS, read, same

BASE = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v138"
BENCH = ("bench_blades", "bilateral", "palm", "bilateral_palm")
DEAD = VARIANTS[-2:]


def key(r):
    return r["variant"], float(r["kg"]), float(r["plan_kg"]), float(r["dt_ms"])


def expected():
    for tag, kg, h in product(
        (*VARIANTS, "bench_head", "bench_blades"), (5, 20), (0.25, 0.5)
    ):
        yield tag, kg, kg, h
        if tag in DEAD:
            yield tag, kg, (20 if kg == 5 else 40), h


BENCH_SUPPORTS = ("head", "pelvis", "thorax", "scapula_l", "scapula_r")


def verify_trace(traces, summary):
    if set(map(key, traces)) != set(map(key, summary)):
        raise ValueError("coverage")
    for r in summary:
        tag, _kg, _plan, h = key(r)
        seq = [x for x in traces if key(x) == key(r)]
        legal = [x for x in seq if not x["axes"]]
        if (
            not legal
            or seq[: len(legal)] != legal
            or len(seq) != len(legal) + bool(r["axes"])
            or float(seq[-1]["ms"]) != float(r["stop_ms"])
            or (not r["axes"] and float(r["stop_ms"]) != 50.0)
            or seq[-1]["axes"] != r["axes"]
            or float(legal[-1]["ms"]) != float(r["valid_ms"])
        ):
            raise ValueError("termination")
        best = current = 0
        peak = 0.0
        for i, x in enumerate(seq, 1):
            fields = (
                "ms",
                "error_Ns",
                "remote_mm",
                "block_l",
                "block_r",
                *BENCH_SUPPORTS,
            )
            if tag in DEAD:
                fields += ("start_gap_mm", "end_gap_mm")
            if not all(math.isfinite(float(x[k])) for k in fields):
                raise ValueError("nonfinite")
            if float(x["ms"]) != h * i or not 0 <= float(x["error_Ns"]) <= 1e-8:
                raise ValueError("clock or bar impulse")
            f = float(x["human_on_bar"])
            if not math.isclose(
                f,
                sum(float(x[k]) for k in ("right", "left", "back")),
                rel_tol=1e-7,
                abs_tol=1e-6,
            ):
                raise ValueError("partition")
            if x["axes"]:
                continue
            if tag in DEAD:
                # Both endpoints of the same valid integration interval.
                clear = min(
                    float(x[k]) for k in ("start_gap_mm", "end_gap_mm", "right", "left")
                ) > 0 and all(
                    float(x[k]) == 0
                    for k in ("block_l", "block_r", "back", "remote_mm")
                )
                current = current + 1 if clear else 0
                if clear:
                    peak = max(peak, float(x["end_gap_mm"]))
                best = max(best, current)
        if (
            sum(all(float(x[k]) > 0 for k in BENCH_SUPPORTS) for x in legal) * h
            != float(r["simultaneous_ms"])
            or best * h != float(r["bilateral_clear_ms"] or 0)
            or peak != float(r["peak_gap_mm"] or 0)
            or max(float(x["human_on_bar"]) for x in legal) != float(r["peak_human_N"])
        ):
            raise ValueError("peak or clearance")


def verify(root):
    files = (
        "bench",
        "capacity",
        "recruit",
        "summary",
        "bones",
        "patch",
        "palm_summary",
        "refine",
        "refine_steps",
    )
    data = {}
    for name in files:
        data[name] = read(root, name)
        if root != BASE:
            same(read(BASE, name), data[name])
    first, palm, refine = [data[n] for n in ("summary", "palm_summary", "refine")]
    for rows, keys in [
        (first, set(expected())),
        (palm, {(v, k, k, h) for v, k, h in product(BENCH, (5, 20), (0.25, 0.5))}),
        (
            refine,
            {
                (v, 20, p, 0.125)
                for v in DEAD + ("bench_blades", "bilateral_palm")
                for p in ((20, 40) if v in DEAD else (20,))
            },
        ),
    ]:
        if len(rows) != len(keys) or set(map(key, rows)) != keys:
            raise ValueError("matrix")
    for x in palm:
        if x["variant"] == "bench_blades":
            y = next(r for r in first if key(x) == key(r))
            same([y], [{k: x[k] for k in y}])
    for row in first + palm + refine:
        if (
            not all(
                math.isfinite(float(row[k]))
                for k in ("peak_human_N", "max_bar_err_Ns", "valid_ms")
            )
            or float(row["max_bar_err_Ns"]) > 1e-8
        ):
            raise ValueError("force")
    if len(data["bones"]) != 8 or any(
        int(r["hits"])
        or min(float(r[k]) for k in ("rib_mm", "mc5_rod_mm", "rod_lower_mm")) <= 0
        for r in data["bones"]
    ):
        raise ValueError("bones")
    verify_trace(data["refine_steps"], refine)
    print(
        "CPU 138 | 36 + 16 + 6 runs including 4 repeat controls | 20 kg sustained lifting not verified | RL locked"
    )


def compact(root):
    for a, b in (
        ("transfer", "summary"),
        ("palm_transfer", "palm_summary"),
        ("refine_transfer", "refine"),
    ):
        traces = read(root, a)
        verify_trace(traces, read(root, b))
    fields = [
        "variant",
        "kg",
        "plan_kg",
        "dt_ms",
        "ms",
        "axes",
        "start_gap_mm",
        "end_gap_mm",
        "block_l",
        "block_r",
        "left",
        "right",
        "back",
        "human_on_bar",
        "remote_mm",
        "error_Ns",
        *BENCH_SUPPORTS,
    ]
    with (root / "refine_steps.csv").open("w", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        w.writeheader()
        w.writerows(traces)


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    if root != BASE:
        compact(root)
    verify(root)
