"""Replay CPU149 public measurements with only the standard library. No model required."""

import json
import sys
from pathlib import Path

from balance_review import ensure, load

ANKLE = "joint_range ankle_angle_r ankle_angle_l"
GAP = "invalid predicted shoulder gap"


def push(d, sign):
    rows = d["trace"]
    force = d["push_N"]
    ensure(
        len(rows) == 150 and d["reason"] == "timeout" and d["stop_ms"] == 1500,
        "duration",
    )
    ensure(abs(force - sign * 41.33050524011225) < 1e-8, "force")
    mass = abs(force) / (0.05 * 9.81)
    prev = 0.0
    chain = 0
    for i, x in enumerate(rows):
        # Reconstruct horizontal impulse from mean foot force and endpoint speeds.
        ensure(abs(mass * (x[3] - prev) - 0.01 * x[8] - x[18]) < 1e-8, "momentum")
        prev = x[3]
        impulse = force * 0.01 if 20 <= i < 30 else 0.0
        ensure(
            abs(x[25] - impulse) < 1e-8 and abs(x[26] - x[18] + impulse) < 1e-8,
            "external impulse",
        )
        if i >= 30:
            chain = chain + 1 if x[21] else 0
        if x[21]:
            ensure(x[24] < 0.5 and abs(x[1]) < 25 and x[23] < 30, "unstable")
    ensure(abs(sum(x[25] for x in rows) - d["impulse_Ns"]) < 1e-8, "pulse sum")
    ensure(
        d["stable_after"] == sum(x[21] for x in rows[30:]) and d["end_streak"] == chain,
        "streak",
    )
    ensure(
        abs(d["peak_error_Ns"] - max(abs(x[26]) for x in rows)) < 1e-8
        and abs(d["max_slip_mm"] - max(x[23] for x in rows)) < 1e-8,
        "peak",
    )


def check(k, d):
    rows = d["trace"]
    warm = k.startswith("warm-")
    pulse = k.startswith("push-")
    ensure(d["ms"] == float(k.split("-")[-1]), "step")
    n = len(rows)
    ensure(0 < n == d["valid"] and n * 10 <= d["stop_ms"] < (n + 1) * 10, "duration")
    ensure(
        0 <= d.get("peak_side_J", d.get("peak_positive_side_J", -1)) <= 1e-9,
        "contact work",
    )
    width = 9 if warm else 27 if pulse else 25
    ensure(len(d["columns"]) == width, "labels")
    for i, x in enumerate(rows, 1):
        ensure(len(x) == width and x[0] == 10 * i, "clock")
        if not warm:
            ensure(x[9] > 0 and abs(x[9] - sum(x[10:14])) < 1e-6, "reaction split")
            ensure(x[21] in (0, 1), "stable flag")
    if pulse:
        push(d, -1 if k.startswith("push--") else 1)
        return
    small = k.startswith("warm-dip-")
    goal = 40 if small else 120
    ensure(d["task"] == ("dip" if small else "shallow"), "task")
    ensure(abs(max(x[1] for x in rows) - d["peak_drop_mm"]) < 1e-6, "peak")
    bottom = False
    lock = 0
    for x in rows:
        flag = x[7 if warm else 20]
        ensure(flag in (0, 1) and flag >= int(bottom), "bottom")
        if flag and not bottom:
            ensure(x[1] >= goal and x[3 if warm else 22] > 20, "switch")
        bottom = bool(flag)
        if warm:
            ensure(x[4] > 0 and x[8] in (0, lock + 1) and (not x[8] or bottom), "lock")
            lock = x[8]
        else:
            lock = lock + 1 if bottom and x[21] else 0
    ensure(
        d["lock"] == lock
        and d["success"] == small
        and (lock >= 50) == small
        and (d["reason"] == "recovered") == small,
        "status",
    )
    a = d["ankle"]
    ensure(
        a["last_ms"] == n * 10
        and len(a["angle_deg"]) == len(a["speed_deg_s"]) == 2
        and all(
            -40.000017143027186 <= x <= lim and abs(lim - 30.000012857270395) < 1e-8
            for x, lim in zip(a["angle_deg"], a["upper_deg"], strict=True)
        ),
        "last accepted state",
    )
    gap = k.startswith(("shallow-intent-", "brake-"))
    if not small:
        ensure(d["reason"] == (GAP if gap else ANKLE), "terminal")
        if not gap:
            ensure(min(a["speed_deg_s"]) > 0, "approaching limit")
    if gap:
        f = d["failure"]
        ensure(
            f["reason"] == GAP
            and min(f["candidate_gap_mm"]) == 0
            and min(f["last_gap_mm"]) > 0
            and (f["rejected_step"] - 1) * d["ms"] == d["stop_ms"],
            "rejection",
        )
    if warm:
        ensure(
            d["source"] == "warm"
            and d["goal_mm"] == goal
            and a["request_changes_ms"] == ([420] if small else []),
            "warm",
        )
        ensure(
            (n == 131 and lock == 50) if small else (not bottom and n == 75),
            "warm outcome",
        )
    else:
        g = d["geometry"]
        ensure(
            0 <= g["max_error_mm"] <= 0.01
            and all(
                lo <= x <= hi
                for (lo, hi), x in zip(g["limits_deg"], g["free_deg"][:3], strict=True)
            ),
            "static target",
        )
        ensure(
            len(d["filters"]) == n and d["stable"] == sum(x[21] for x in rows),
            "control history",
        )
        if k.startswith("brake-"):
            ensure(
                d["mode"] == "brake"
                and any(
                    f[0] == 0 and not x[20]
                    for f, x in zip(d["filters"], rows, strict=True)
                ),
                "brake",
            )


def review(src, dest=None):
    cases = {}
    if dest:
        ensure(src.resolve() != dest.resolve(), "use separate output")
        ankle = load(src, "ankle")
    for ms in (0.5, 0.25):
        keys = [
            "warm-dip",
            "warm-shallow",
            "push--1",
            "push-1",
            "shallow-intent",
            "markers-intent",
        ]
        if ms == 0.5:
            keys += ["cycle-markers-intent", "brake-markers-intent"]
        for label in keys:
            k = f"{label}-{ms}"
            d = load(src, k)
            if dest and not k.startswith("push-"):
                d["ankle"] = ankle[k]
            check(k, d)
            cases[k] = d
        x, y = [cases[f"warm-{name}-{ms}"] for name in ("dip", "shallow")]
        switch = next(row[0] for row in x["trace"] if row[7])
        ensure(
            switch == y["baseline_bottom_ms"] == 420
            and all(
                a[:7] == b[:7]
                for a, b in zip(x["trace"][:42], y["trace"][:42], strict=True)
            ),
            "matched start",
        )
        ensure(
            cases[f"push--1-{ms}"]["trace"][:20] == cases[f"push-1-{ms}"]["trace"][:20],
            "pre-pulse",
        )
    summary = {
        k: {j: v for j, v in d.items() if j not in ("trace", "columns", "filters")}
        for k, d in cases.items()
    }
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        for k, d in {**cases, "results": summary}.items():
            (dest / (k + ".json")).write_text(json.dumps(d, allow_nan=False) + "\n")
    else:
        ensure(load(src, "results") == summary, "index")
    print(
        len(cases),
        "records checked, 40 mm recovered",
        sum(x.get("success", False) for x in cases.values()),
        "120 mm recovered",
        sum(
            x.get("success", False)
            for x in cases.values()
            if x.get("task") == "shallow"
        ),
    )


if __name__ == "__main__":
    review(*map(Path, sys.argv[1:]))
