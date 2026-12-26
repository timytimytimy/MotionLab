"""Recount complete windows and check the 40 and 80 mm matched tests without MuJoCo."""

import json
import sys
from math import degrees
from pathlib import Path

from balance_review import ensure, load

ORIGINAL = {
    f"{task}-original-{ms}-0" for task in ("bridge", "dip") for ms in (0.5, 0.25)
}
REQUIRED = {
    f"dip-{mode}-0.5-{force}"
    for mode in ("original", "balance")
    for force in (-20, 0, 20)
} - ORIGINAL
REQUIRED.update(
    (
        "bridge-balance-0.5-0",
        "bridge-balance-0.25-0",
        "bridge-hip-0.5-0",
        "bridge-ankle-0.5-0",
        "dip-ankle-0.5-0",
    )
)

REQUIRED.update(
    f"dip-ankle-{ms}-{force}" for ms in (0.5, 0.25) for force in (-20, 0, 20)
)
REQUIRED.update(f"dip-original-0.25-{force}" for force in (-20, 20))


def check(k, d, m, s):
    rows = d["trace"]
    n = d["valid"]
    task, mode, force, ms = d["task"], d["mode"], d["force_N"], d["ms"]
    ensure(
        k == f"{task}-{mode}-{ms}-{force}"
        and force in (-20, 0, 20)
        and ms in (0.25, 0.5),
        "identity",
    )
    ensure(
        0 < n == len(rows) == len(m["trace"]) == len(s["trace"]) - 1
        and d["attempts"] == n + int(not d["valid_end"]),
        "complete windows",
    )
    ensure(
        s["reason"] == d["reason"]
        and s["stop_ms"] == d["stop_ms"]
        and s["success"] == d["success"],
        "termination",
    )
    goal = 40 if task == "dip" else 80
    prev = 0.0
    lock = 0
    bottom = False
    mass = 41.33050524011225 / (0.05 * 9.81)
    for i, (x, f, q) in enumerate(
        zip(rows, m["trace"], s["trace"][1:], strict=True), 1
    ):
        ensure(
            len(x) == 34
            and len(f) == 17
            and len(q) == 17
            and x[0] == f[0] == q[0] == 10 * i,
            "clock",
        )
        ensure(
            abs(x[1] - q[1]) < 0.001 and abs(x[3] * 1000 - q[3]) < 0.001, "kinematics"
        )
        ensure(
            x[9] > 0 and abs(x[9] - sum(x[10:14])) < 1e-6 and min(x[28:30]) > 0,
            "contacts",
        )
        ensure(
            abs(mass * (x[3] - prev) - 0.01 * x[8] - x[18]) < 1e-8,
            "horizontal momentum",
        )
        prev = x[3]
        pulse = force * 0.01 if 20 < i <= 25 else 0
        ensure(
            abs(x[26] - pulse) < 1e-9 and abs(x[18] - x[26] - x[27]) < 1e-9,
            "test impulse",
        )
        ensure(
            0 <= f[-1] <= 1e-7
            and min(f[4:14:3]) >= 0
            and all(0 <= f[j] <= 1 for j in (6, 9, 12, 15)),
            "muscle",
        )
        ensure(x[20] in (0, 1) and x[21] in (0, 1) and x[20] >= int(bottom), "flags")
        if not bottom or mode == "original":
            ensure(not any(x[30:]), "early or baseline correction")
        elif mode == "ankle":
            ensure(x[31:33] == [0.0, 0.0], "unexpected pitch control")
        else:
            start = s["trace"][i - 1]
            ensure(
                abs(degrees(x[31]) - start[4]) < 0.001
                and abs(degrees(x[32]) - start[5]) < 0.001,
                "feedback timing",
            )
        if not bottom and x[20]:
            ensure(x[1] >= goal and x[22] > 20, "depth")
        bottom = bool(x[20])
        if x[21]:
            ensure(abs(x[1]) < 25 and x[23] < 30 and x[24] < 0.5, "stability")
        lock = lock + 1 if x[21] and bottom else 0
        ensure(x[25] == lock == q[12] and x[20] == q[11], "streak")
    ensure(
        abs(sum(x[26] for x in rows) - d["impulse_Ns"]) < 1e-8
        and abs(d["impulse_Ns"] - 0.05 * force) < 1e-8,
        "total impulse",
    )
    ensure(
        d["lock_max"] == max(x[25] for x in rows)
        and abs(d["peak_drop_mm"] - max(x[1] for x in rows)) < 1e-6
        and 0 <= d["peak_side_J"] <= 1e-9,
        "summary",
    )
    ensure((d["reason"] == "recovered") == d["success"] == (lock >= 50), "recovery")
    if d["valid_end"]:
        ensure(
            d["stop_ms"] == 10 * n
            and (
                d["success"]
                or d["reason"] == "fall"
                or (d["reason"] == "timeout" and n == (150 if task == "dip" else 200))
            ),
            "end",
        )
    else:
        ensure(
            not d["success"]
            and (
                d["reason"].startswith("joint_range ")
                or d["reason"] == "invalid predicted shoulder gap"
            )
            and 10 * n <= d["stop_ms"] <= 10 * (n + 1),
            "veto",
        )


def paired(a, b):
    trace = a["trace"]
    end = next(i for i, x in enumerate(b["trace"]) if x[11])
    ensure(
        a["paired_windows"] == end and trace[: end + 1] == b["trace"][: end + 1],
        "paired prefix",
    )
    ensure(trace[end + 1] != b["trace"][end + 1], "no intervention")


def course(src, out=None):
    rows = []
    for i, force in enumerate((0, -3, -6, 6)):
        d = load(src, f"pulse{i}")
        x = d["trace"]
        ensure(
            d["force_N"] == force
            and d["start_ms"] == 450
            and d["seed"] == 7
            and abs(d["impulse_Ns"] - 0.05 * force) < 1e-7,
            "course pulse",
        )
        ensure(
            len(x) == d["valid_windows"] == d["steps"] - int(not d["valid"])
            and len(x) >= 50
            and d["peak_side_J"] <= 1e-9,
            "course length",
        )
        ensure(
            abs(max(q[0] for q in x) - d["peak_mm"]) < 1e-6
            and max(q[3] for q in x) == d["lock"],
            "course metrics",
        )
        if rows:
            ensure(
                x[:45] == rows[0]["trace"][:45] and x[45] != rows[0]["trace"][45],
                "course prefix",
            )
        if d["valid"]:
            ensure(
                d["reward"] is not None
                and (d["reason"] == "timeout") == d["cut"]
                and (not d["cut"] or len(x) == 150),
                "course terminal",
            )
        else:
            ensure(
                d["reward"] is None and not d["success"] and not d["cut"],
                "course exclusion",
            )
        rows.append(d)
    initial = load(Path(__file__).resolve().parents[1] / "handbook", "ppo-pulse")[
        "control_before"
    ][0]
    ensure(
        rows[0]["reason"] == initial["reason"]
        and rows[0]["lock"] == initial["lock"]
        # Same cross-machine comparison as dip_transfer.run; retain the raw delta below.
        and abs(rows[0]["peak_mm"] - initial["peak_mm"]) < 1e-3,
        "timeout fixture",
    )
    print("archive peak difference in mm", rows[0]["peak_mm"] - initial["peak_mm"])
    if out is not None:
        for i, d in enumerate(rows):
            save(out, f"pulse{i}", d)
    return [(r["force_N"], r["reason"], r["lock"]) for r in rows]


def inputs(d, cases):
    a, b = [cases[f"dip-original-0.5-{f}"]["trace"][25] for f in (20, -20)]
    goal = d["goal_m"]
    h = d["height_m"]
    t = d["time_s"]
    ensure(
        d["shape"] == [11]
        and d["checked_states"] == 52
        and d["action_rms"] == 0
        and goal == 0.04
        and abs(t * t * 9.81 - h) < 1e-9,
        "input schema",
    )
    ensure(
        abs((a[3] - b[3]) * 0.001 - d["vx_m_s"]) < 1e-6
        and abs((a[2] - b[2]) * 0.001 - d["dx_m"]) < 1e-6,
        "input state",
    )
    ensure(
        abs(d["scaled_vx"] - d["vx_m_s"] * t / goal) < 1e-6
        and abs(d["scaled_dx"] - d["dx_m"] / goal) < 1e-6
        and abs(degrees(d["scaled_pitch"] * goal / h) - (a[4] - b[4])) < 0.001
        and abs(degrees(d["scaled_rate"] * goal / (h * t)) - (a[5] - b[5])) < 0.001,
        "input scales",
    )


def review(src, out=None):
    data = load(src, "states")
    cases = data["cases"]
    keys = set(cases) - ORIGINAL
    ensure(ORIGINAL <= set(cases) and REQUIRED == keys, "incomplete matrix")
    summary = {}
    for k in sorted(cases):
        s = cases[k]
        task, mode, condition = k.split("-", 2)
        if mode != "original":
            paired(s, cases[f"{task}-original-{condition}"])
        if k in ORIGINAL:
            group, key = (
                ("cpu-v149", "warm-dip-") if task == "dip" else ("cpu-v151", "closed-")
            )
            ref = load(
                Path(__file__).resolve().parents[1] / "handbook" / group,
                key + condition.split("-")[0],
            )
            ensure(
                len(s["trace"]) == ref["valid"] + 1
                and all(s[i] == ref[i] for i in ("success", "reason", "stop_ms")),
                "archive",
            )
            ensure(
                all(
                    abs(x[1] - q[1]) < 0.001 and x[-1 if task == "dip" else 15] == q[12]
                    for x, q in zip(ref["trace"], s["trace"][1:], strict=True)
                ),
                "reference",
            )
        else:
            d = load(src, k)
            f = load(src, "loads-" + k)
            check(k, d, f, s)
            if out is not None:
                for label, item in ((k, d), ("loads-" + k, f)):
                    save(out, label, item)
        summary[k] = [s["reason"], s["stop_ms"], 10 * max(q[12] for q in s["trace"])]
    reload_check = load(src, "reload")
    ensure(
        reload_check == {"steps": 600, "action_max_error": 0, "trained_steps": 0},
        "SB3 reloaded head",
    )
    transform = load(src, "inputs")
    inputs(transform, cases)
    if out is not None:
        save(out, "reload", reload_check)
        save(out, "inputs", transform)
        save(out, "states", data)
    return summary


def save(folder, key, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (key + ".json")).write_text(
        json.dumps(rows, allow_nan=False).replace("], [", "],\n [") + "\n"
    )


if __name__ == "__main__":
    args = list(map(Path, sys.argv[1:]))
    print(json.dumps(review(*args), indent=2))
    print(course(args[0] / "course", args[1] / "course" if len(args) > 1 else None))
