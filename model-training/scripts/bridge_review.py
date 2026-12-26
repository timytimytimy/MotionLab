"""Check the 80 mm frozen controller and matched commands. No RL or policy search."""

import json
import math
import sys
from pathlib import Path

from balance_review import ensure, load

RATES = (0.5, 0.25)
SOURCES = {f"closed-{ms}": (ms, None) for ms in RATES}
SOURCES.update({f"fixed-{d}-at-{ms}": (ms, d) for ms, d in (RATES, RATES[::-1])})
PAIR_COLS = [
    "ms",
    "excitation_rms",
    "native_activation_rms",
    "shoulder_activation_rms",
    "excitation_max",
]


def compare(folder, records):
    import numpy as np

    files = {}
    for k, (ms, donor) in SOURCES.items():
        with np.load(folder / (k + ".npz")) as f:
            files[k] = dict(f)
        r = records[k]
        v = files[k]
        for label in ("bias", "initial", "names"):
            np.testing.assert_array_equal(files["closed-0.5"][label], v[label])
        np.testing.assert_array_equal(v["initial"], v["obs"][0])
        ensure(
            v["obs"].shape == (r["valid"] + 1, 1154)
            and v["commands"].shape == (r["attempts"], 438),
            "private length",
        )
        cmd = v["commands"]
        v["u"] = np.clip(cmd + v["bias"], 0, 1)
        np.testing.assert_array_equal(
            v["obs"][1:, 709:1147], v["u"][: r["valid"]].astype(np.float32)
        )
        if donor is not None:
            base = files[f"closed-{donor}"]
            for k2 in ("commands", "u"):
                np.testing.assert_array_equal(v[k2], base[k2][: len(cmd)])

    def rms(x):
        return np.sqrt(np.mean(x**2, axis=1))

    result = {}
    for k, (_, donor) in list(SOURCES.items())[1:]:
        ref = files["closed-" + str(donor or 0.5)]
        alt = files[k]
        n = min(len(ref["obs"]), len(alt["obs"])) - 1
        du = alt["u"][:n] - ref["u"][:n]
        da = (
            alt["obs"][1 : n + 1, 271:709].astype(float)
            - ref["obs"][1 : n + 1, 271:709]
        )
        if donor is None:
            np.testing.assert_array_equal(
                alt["requests"][: n + 1], ref["requests"][: n + 1]
            )
        result[k] = {
            "columns": PAIR_COLS,
            "trace": np.column_stack(
                (
                    10 * np.arange(1, n + 1),
                    rms(du),
                    rms(da[:, :416]),
                    rms(da[:, 416:]),
                    np.max(abs(du), axis=1),
                )
            ).tolist(),
            "matched_requests": n + 1 if donor is None else 0,
            "matched_inputs": len(alt["commands"]) if donor is not None else 0,
        }
    return result


GAP = "invalid predicted shoulder gap"
SPINE = "joint_range T12_L1_FE"


def check_trace(d, f, ms, donor):
    n = d["valid"]
    r = d["trace"]
    ensure(d["ms"] == ms and d["donor"] == donor and not d["success"], "fixture")
    ensure(
        n == len(r) == len(f["trace"]) > 0
        and len(d["columns"]) == 18
        and len(f["columns"]) == 17,
        "trace length",
    )
    previous = [0] * 18
    for i, (x, y) in enumerate(zip(r, f["trace"], strict=True), 1):
        ensure(len(x) == 18 and len(y) == 17 and x[0] == y[0] == i * 10, "boundary")
        ensure(
            min(x[6:8]) > 0 and x[11] > 0 and 0 <= x[13] < 30 and x[17] <= 1e-9,
            "contact",
        )
        ensure(
            0 <= y[-1] <= 1e-7
            and all(0 <= y[j] <= 1 for j in (6, 9, 12, 15))
            and min(y[4:14:3]) >= 0,
            "muscle",
        )
        ensure(
            previous[14] <= x[14] <= 1 and x[14] in (0, 1) and x[16] >= previous[16],
            "flags",
        )
        if x[14] > previous[14]:
            ensure(x[1] >= 80 and x[9] > math.degrees(0.35), "depth")
        if x[15]:
            ensure(x[14] and abs(x[1]) < 25 and x[15] == previous[15] + 1, "lock")
        previous = x
    ensure(
        d["lock_max"] == max(x[15] for x in r) < 50
        and d["retries"] >= r[-1][16]
        and abs(d["peak_drop_mm"] - max(x[1] for x in r)) < 1e-8
        and 0 <= d["peak_side_J"] <= 1e-9,
        "summary",
    )
    if d["reason"] == "prefix_end":
        ensure(
            donor is not None and d["attempts"] == n and d["stop_ms"] == n * 10,
            "prefix",
        )
    else:
        ensure(
            d["attempts"] == n + 1 and 10 * n <= d["stop_ms"] <= 10 * (n + 1),
            "invalid window",
        )
    if d["reason"] == GAP:
        a = d["failure"]
        ensure(
            a["reason"] == GAP
            and a["rejected_step"] == 1 + d["stop_ms"] / ms
            and min(a["last_gap_mm"]) > 0
            and min(a["candidate_gap_mm"]) == 0,
            "candidate",
        )
    elif d["reason"] == SPINE:
        ensure(
            d["final_T12_L1_deg"] < d["range_deg"][0]
            and all(d["range_deg"][0] <= x[4] <= d["range_deg"][1] for x in r),
            "range",
        )


def branches(f, d):
    ms = d["ms"]
    ticks = [200, 400, 600, 750, 800, 850, 900, 910, 920]
    if ms == 0.25:
        ticks += [1100, 1300, 1500, 1600, 1610]
    ensure([x["start_ms"] for x in f] == ticks, "branch coverage")
    for record in f:
        t = record["start_ms"]
        a, b = record["native"], record["alternate"]
        ensure(record["source"] == ms == a["ms"] and b["ms"] == 0.75 - ms, "rate")
        for v in (a, b):
            if t == ticks[-1]:
                ensure(
                    not v["valid"]
                    and v["reason"] == d["reason"]
                    and abs(v["stop_ms"] - d["stop_ms"]) <= 0.5,
                    "terminal",
                )
            else:
                ensure(
                    v["valid"]
                    and v["reason"] == "running"
                    and abs(v["stop_ms"] - t - 10) < 1e-7
                    and min(v["left_mm"], v["right_mm"]) > 0
                    and v["peak_J"] <= 1e-9,
                    "fork",
                )
        if a["valid"]:
            row = d["trace"][t // 10]
            for label, j in zip(
                ("drop_mm", "spine_deg", "left_mm", "right_mm", "support_N"),
                (1, 4, 6, 7, 11),
                strict=True,
            ):
                ensure(abs(a[label] - row[j]) < 1e-8, "source replay")
        else:
            ensure(abs(a["stop_ms"] - d["stop_ms"]) < 1e-7, "source stop")


def interventions(swap, feedback):
    keys = {(s, d, m) for s in RATES for d in RATES for m in RATES}
    ensure(
        len(swap) == 8 and {(x["source"], x["donor"], x["ms"]) for x in swap} == keys,
        "factorial",
    )
    for v in swap:
        ok = v["donor"] == 0.25
        ensure(
            v["valid"] == ok
            and v["reason"] == ("running" if ok else GAP)
            and v["end_right_mm"] > 0,
            "command",
        )
        ensure(
            (v["stop_ms"] == 930 and v["rejected_right_mm"] is None)
            if ok
            else (920 <= v["stop_ms"] < 930 and v["rejected_right_mm"] == 0),
            "swap endpoint",
        )
    ensure(feedback["right_channels"] == 19 and feedback["peak_difference"] > 0, "mask")
    cases = feedback["trials"]
    ensure(
        len(cases) == 8
        and {(x["source"], x["swap"]) for x in cases}
        == {(s, k) for s in RATES for k in ("position", "velocity", "right", "other")},
        "feedback coverage",
    )
    for v in cases:
        ok = v["source"] == 0.25
        if v["swap"] == "velocity":
            ok = not ok
        if v["swap"] == "right":
            ok = False
        ensure(
            v["valid"] == ok
            and v["reason"] == ("running" if ok else GAP)
            and min(v["delta_rms"], v["donor_error_rms"]) > 0,
            "feedback",
        )
        ensure(
            (v["stop_ms"] == 930 and v["candidate_mm"] is None)
            if ok
            else (920 <= v["stop_ms"] < 930 and min(v["candidate_mm"]) == 0),
            "feedback endpoint",
        )


def review(folder, public=None):
    keys = [
        *SOURCES,
        *["loads-" + k for k in SOURCES],
        "witness",
        "fork-0.25",
        "fork-0.5",
        "swap",
        "feedback",
    ]
    data = {k: load(folder, k) for k in keys}
    for k, (ms, donor) in SOURCES.items():
        check_trace(data[k], data["loads-" + k], ms, donor)
        if donor is None:
            branches(data["fork-" + str(ms)], data[k])
    interventions(data["swap"], data["feedback"])
    a, b = data["closed-0.5"], data["closed-0.25"]
    for k, expected in (
        ("fixed-0.25-at-0.5", "joint_range cmc_flexion_r"),
        ("fixed-0.5-at-0.25", GAP),
    ):
        ensure(data[k]["reason"] == expected, "fixed outcome")
    w = data["witness"]
    ensure(
        a["reason"] == GAP
        and b["reason"] == SPINE
        and a["valid"] == 92
        and b["valid"] == 161
        and a["retries"] == 17
        and b["retries"] == 0
        and all(next(x[0] for x in r["trace"] if x[14]) == 370 for r in (a, b)),
        "fixture outcomes",
    )
    ensure(
        w["step"] == a["failure"]["rejected_step"]
        and not w["accepted"]
        and w["initial_mm"] == a["failure"]["last_gap_mm"]
        and w["strict_pairs"] > 0
        and w["independent_end_mm"] == 0
        and w["linear_end_mm"] < 0
        and abs(w["start_ms"] - a["stop_ms"]) < 1e-7,
        "geometry",
    )
    pairs = compare(folder, data) if public is not None else load(folder, "comparisons")
    data["comparisons"] = pairs
    ensure(set(pairs) == set(SOURCES) - {"closed-0.5"}, "comparisons")
    for k, p in pairs.items():
        donor = SOURCES[k][1]
        ref = data["closed-" + str(donor or 0.5)]
        n = min(ref["valid"], data[k]["valid"])
        rows = p["trace"]
        ensure(p["columns"] == PAIR_COLS and len(rows) == n, "coverage")
        for i, r in enumerate(rows, 1):
            ensure(
                len(r) == 5
                and r[0] == i * 10
                and 0 <= r[1] <= r[4] <= 1
                and min(r[2:4]) >= 0,
                "paired trace",
            )
        if donor is None:
            ensure(
                p["matched_requests"] == 93 and rows[0][4] == 0 and rows[1][1] > 0,
                "closed",
            )
        else:
            ensure(
                p["matched_inputs"] == data[k]["attempts"] <= ref["attempts"]
                and max(r[4] for r in rows) == 0,
                "fixed",
            )
    if public is not None:
        public.mkdir(parents=True, exist_ok=True)
        for k, v in data.items():
            (public / (k + ".json")).write_text(
                json.dumps(v, allow_nan=False).replace("], [", "],\n [") + "\n"
            )
    return {
        k: (data[k]["valid"], data[k]["reason"], data[k]["stop_ms"]) for k in SOURCES
    }


if __name__ == "__main__":
    print(review(*map(Path, sys.argv[1:])))
