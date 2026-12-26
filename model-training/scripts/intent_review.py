"""Public cross-check of the sensor-triggered trial and its paired controls. Standard library."""

import json
import math
import sys
from pathlib import Path

from balance_review import ensure, load, match, validate


def scores(d):
    validate(d)
    bottom = False
    x = v = 0.0
    w = d["omega"]
    totals = [0.0] * 4
    for i, (row, control) in enumerate(zip(d["trace"], d["filters"], strict=True)):
        a, pos, speed, r = control
        if d["mode"] == "intent":
            ensure(a == int(not bottom), "causal switch")
        else:
            ensure(a == d["filters"][0][0], "constant request")
        k = v + w * (x - a)
        decay = math.exp(-w / 100)
        x, v = a + decay * (x - a + k / 100), decay * (v - w * k / 100)
        ensure(abs(x - pos) + abs(v - speed) < 2e-9, "filter state")
        event = 2 * (row[20] - int(bottom)) + 8 * int(
            d["success"] and i + 1 == d["valid"]
        )
        bottom = bool(row[20])
        ensure(-0.500001 <= r - event <= 1.000001, "running score")
        new = (r - event) / d["horizon"] + event
        for j, amount in enumerate((r, new, r * 0.99**i, new * 0.99**i)):
            totals[j] += amount
    return totals


def export(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError("separate output")
    dst.mkdir(parents=True, exist_ok=True)

    def save(name, d):
        (dst / (name + ".json")).write_text(json.dumps(d, allow_nan=False) + "\n")

    for key in (
        "intent-0.5",
        "intent-0.25",
        "hold-0.5-0.5",
        "hold-0.0-0.5",
        "resume-0.5",
        "frozen",
        "full",
        "scores",
    ):
        save(key, load(src, key))
    for ms in ("0.5", "0.25"):
        name = f"momentum-intent-{ms}"
        d = load(src, name)
        del d["poses_deg"], d["pose_columns"]
        save(name, d)
    d = load(src, "load-intent-0.5")

    def select(row):
        return row[:4] + row[7:11] + row[-2:]

    d["columns"] = select(d["columns"])
    d["trace"] = [select(x) for x in d["trace"]]
    save("moments", d)
    for seed in (7, 17, 27):
        save(f"seed-{seed}", load(src / "paired" / f"seed-{seed}", "directions"))


def progress_check(d, record):
    previous = total = discounted = 0.0
    lock = 0
    for i, (row, cost) in enumerate(zip(d["trace"], record["cost"], strict=True)):
        ensure(-0.15 <= cost <= 0, "muscle costs")
        lock = lock + 1 if row[20] and row[21] else 0
        fraction = row[1] / 40
        value = (
            2 + max(0, 1 - abs(fraction)) + lock / 50
            if row[20]
            else max(0, min(1, fraction))
        )
        reward = value - previous + cost + 3 * int(d["success"] and i + 1 == d["valid"])
        previous = value
        total += reward
        discounted += reward * 0.99**i
    ensure(
        abs(record["total"] - total) < 1e-8
        and abs(record["discounted"] - discounted) < 1e-8,
        "progress rewards",
    )


def review(folder):
    scores_main = load(folder, "scores")
    for name in ("intent-0.5", "intent-0.25", "hold-0.0-0.5", "hold-0.5-0.5"):
        progress_check(load(folder, name), scores_main[name])
    for field in ("total", "discounted"):
        ensure(
            min(scores_main["intent-" + ms][field] for ms in ("0.5", "0.25"))
            > max(
                scores_main["hold-" + level + "-0.5"][field] for level in ("0.0", "0.5")
            ),
            "progress ranking",
        )
    full = load(folder, "full")
    ensure(
        full["same_reload"]
        and full["checked_observations"] == full["steps"] == 150
        and full["timeouts"] == 1
        and full["successes"] == 0,
        "frozen episode",
    )
    for seed in (7, 17, 27):
        d = load(folder, f"seed-{seed}")
        runs = d["runs"]
        match(runs)
        ensure(
            d["seed"] == seed and d["reset_seed"] == 7 and d["hold"] and d["ms"] == 0.5,
            "protocol",
        )
        for r in runs.values():
            ensure(
                len(r["cosine"]) == 30
                and all(-1.0000001 <= x <= 1.0000001 for x in r["cosine"]),
                "cosines",
            )
            ensure(
                all(abs(row[3] - r["trace"][0][3]) < 1e-9 for row in r["trace"]),
                "fixed norm",
            )
            ensure(
                all(
                    abs(x - y) < 1e-8
                    for x, y in zip(r["last"], r["trace"][-1], strict=True)
                ),
                "last frame",
            )
        print(
            seed,
            "peak drop mm",
            {k: round(r["peak_drop_mm"], 3) for k, r in runs.items()},
        )
    for ms in ("0.25", "0.5"):
        d = load(folder, "intent-" + ms)
        ensure(
            d["discrete"]
            and d["mode"] == "intent"
            and d["ms"] == float(ms)
            and d["horizon"] == 150
            and d["valid"] <= 150
            and d["success"]
            and d["stop_ms"] == 10 * d["valid"],
            "deadline",
        )
        result = scores(d)
        print(ms, d["stop_ms"], "ms", result)
        q = load(folder, "momentum-intent-" + ms)
        ensure(
            all(
                0 <= u < v
                for u, v in zip(
                    q["final_50_peak_knee_hip_speed_drift"],
                    [0.30, 0.35, 0.50, 0.10],
                    strict=True,
                )
            ),
            "endpoints",
        )
        h = 0.0
        for a, b in zip(q["trace"], d["trace"], strict=True):
            ensure(
                a[0] == b[0] and abs(a[1] - h - a[3] - a[4]) < 1e-7, "angular impulse"
            )
            h = a[1]
    for level in (0.0, 0.5):
        c = load(folder, f"hold-{level}-0.5")
        ensure(
            c["mode"] == "hold"
            and c["filters"][0][0] == level
            and c["horizon"] == 150
            and c["reason"] == "timeout"
            and not c["trace"][-1][20],
            "hold",
        )
        control = scores(c)
        ensure(result[1] > control[1] and result[3] > control[3], "completion vs hold")
        print("hold", level, control)
    f = load(folder, "moments")
    for a, b in zip(f["trace"], d["trace"], strict=True):
        ensure(
            a[0] == b[0]
            and abs(a[1] - b[16]) < 1e-7
            and abs(a[3] - b[14]) < 1e-7
            and 0 <= a[7] <= 1e-7,
            "moment",
        )
        ensure(all(0 <= n <= 20 and n == int(n) for n in a[-2:]), "forefoot count")
    resume = load(folder, "resume-0.5")
    ensure(
        resume["exact_commands"] == d["valid"]
        and resume["exact_obs"] == d["valid"] + 1
        and resume["checkpoint_ms"] == next(x[0] for x in d["trace"] if x[20])
        and resume["resumed_steps"] == 3
        and resume["layout_rejected"]
        and resume["changed"]
        and resume["zero_residual_steps"] == 3,
        "resume",
    )
    for x, n in zip(load(folder, "frozen"), [1, 439], strict=True):
        ensure(
            x["frozen"]
            and x["action_dim"] == n
            and x["obs_dim"] == 1160
            and x["windows"] == 16
            and x["peak_side_J"] <= 1e-9,
            "frozen",
        )
    print("ok")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        export(Path(sys.argv[1]), Path(sys.argv[2]))
    review(Path(sys.argv[-1]))
