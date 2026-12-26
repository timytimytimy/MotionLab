"""Check CPU150 with the standard library, including failed counterfactuals."""

import sys
from pathlib import Path

from balance_review import ensure, load


def check_event(d, r):
    fail = r["failure"]
    ensure(
        d["ms"] in (0.25, 0.5)
        and abs(d["start_ms"] - d["ms"] * r["substep"]) < 1e-7
        and d["step"] == r["substep"] + 1 == fail["rejected_step"]
        and r["boundary_ms"] <= d["start_ms"] + 1e-7 < r["boundary_ms"] + 10,
        "clock",
    )
    ensure(
        not d["accepted"]
        and not r["valid_transition"]
        and r["done"]
        and not r["cut"]
        and r["reward"] == -5
        and r["fields_checked"] == 16,
        "invalid step",
    )
    ensure(
        fail["reason"] == "invalid predicted shoulder gap"
        and fail["candidate_gap_mm"][1] == 0
        and abs(fail["candidate_gap_mm"][0] - d["predicted_left_mm"]) < 1e-9
        and all(
            abs(x - y) < 1e-9
            for x, y in zip(fail["last_gap_mm"], d["initial_mm"], strict=True)
        ),
        "replay",
    )
    ensure(
        d["strict_pairs"] > 0
        and d["independent_end_mm"] == 0
        and d["initial_error_mm"] < 1e-7
        and d["normal_error"] < 1e-8,
        "mesh",
    )
    ensure(
        d["normal_speed_mm_s"] < 0
        and d["linear_end_mm"] < 0
        and abs(d["spring_at_zero_N"] - 100.5965784) < 1e-8
        and abs(d["tangent_trial_N"] + 20 * d["linear_end_mm"] - d["spring_at_zero_N"])
        < 1e-6,
        "normal force",
    )
    a, b = d["contact_fraction"]
    ensure(0 < a < b < 1 and b - a <= 1e-6, "bracket")
    trace = d["trace"]
    ensure(
        len(trace) == 17 and trace[0][1:] == d["initial_mm"] and trace[-1][2] == 0,
        "endpoints",
    )
    for i, (t, left, right) in enumerate(trace):
        ensure(
            t == i / 16
            and left > 0
            and ((t <= a and right > 0) or (t >= b and right == 0)),
            "sweep",
        )


def check_controls(data, w):
    ensure(set(data) == {"all", "only", "omit"}, "coverage")
    for k, n in (("all", 0), ("only", 419), ("omit", 19)):
        row = data[k]
        rows = row["trace"]
        ensure(
            row["changed_channels"] == n
            and row["stop_ms"] == row["steps"] * w["ms"]
            and 0 <= row["peak_positive_J"] <= 1e-9
            and min(row["min_mm"]) > 0,
            "control",
        )
        ensure(
            abs(row["last_drop_mm"] - rows[-1][1]) < 1e-8
            and max(x[5] for x in rows) == row["max_vertical_error_Ns"]
            and 0 <= row["stop_ms"] - rows[-1][0] <= 10,
            "end",
        )
        for i, x in enumerate(rows, 1):
            ensure(x[0] == 10 * i and min(x[2:4]) > 0, "time")
    ensure(
        data["only"]["reason"] == "prefix_end"
        and data["omit"]["reason"] == "joint_range sternoclavicular_r3_r",
        "ablation outcome",
    )
    ensure(
        data["all"]["steps"] + 1 == w["step"]
        and data["all"]["reason"] == "invalid predicted shoulder gap",
        "matched event",
    )


def review(src):
    witness = load(src, "witness")
    guard = load(src, "guard")
    ensure(
        len(guard) == 2
        and {x["ms"] for x in guard} == {0.5, 0.25}
        and len(witness) == 4,
        "count",
    )
    for g in guard:
        ms = str(g["ms"])
        ensure(
            g["accepted"] == g["buffer_pos"] == 0
            and g["replayed_actions"] == 1
            and g["params_equal"]
            and g["substep"] + 1 == witness["free" + ms]["step"],
            "buffer",
        )
        for name in ("free", "brake"):
            key = name + ms
            r = load(src, key + ".replay")
            ensure(r["label"] == key and witness[key]["ms"] == g["ms"], "key")
            check_event(witness[key], r)
        check_controls(load(src, "ablate-free" + ms), witness["free" + ms])
    print("4 rejections, 2 empty rollout buffers, 6 command prefixes verified")


if __name__ == "__main__":
    review(Path(sys.argv[1]))
