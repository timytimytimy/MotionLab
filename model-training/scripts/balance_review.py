"""Summarize synthetic 100 Hz records without the body, weights or private controls."""

import json
import math
import sys
from pathlib import Path


def load(folder, key):
    row = json.loads((folder / (key + ".json")).read_text())
    json.dumps(row, allow_nan=False)
    return row


def ensure(condition, label):
    if not condition:
        raise ValueError(label)


def validate(d):
    rows = d["trace"]
    ensure(len(rows) == d["valid"] > 0, "duration")
    lock = 0
    bottom = False
    for i, x in enumerate(rows, 1):
        ensure(x[0] == 10 * i and len(x) == 25, "clock")
        ensure(x[9] > 0 and abs(sum(x[10:14]) - x[9]) < 1e-6, "load split")
        ensure(x[20] in (0, 1) and x[21] in (0, 1) and x[20] >= int(bottom), "flags")
        if not bottom and x[20]:
            ensure(x[1] >= 40 and x[22] > math.degrees(0.35), "dip start")
        bottom = bool(x[20])
        lock = lock + 1 if x[21] and (bottom or d["task"] == "stand") else 0
        if x[21]:
            ensure(
                abs(x[1]) < 25
                and x[23] < 30
                and x[24] < 0.5
                # Support clock samples pre-step. The previous endpoint starts this interval.
                and (i == 1 or abs(rows[i - 2][22]) < math.degrees(0.30)),
                "stable flags",
            )
    ensure(
        d["lock"] == lock and d["stable"] == sum(x[21] for x in rows), "stable windows"
    )
    ensure(
        d["success"]
        == (d["task"] == "dip" and bottom and lock >= 50)
        == (d["reason"] == "recovered"),
        "recovery status",
    )
    if d["reason"] == "timeout":
        ensure(d["valid"] == d.get("horizon", 150), "timeout")
    if d["reason"].startswith("joint_range"):
        ensure(rows[-1][0] < d["stop_ms"] <= rows[-1][0] + 10, "rejection")
    for name, i in (("cp_behind", 4), ("com_behind", 2)):
        ensure(
            d["first"].get(name) == next((x[0] for x in rows if x[i] < x[6]), None),
            name,
        )
    if d.get("discrete"):
        ensure(0 <= d["peak_positive_side_J"] <= 1e-9, "contact energy")
    if "energy" in d:
        energy = d["energy"]
        ensure(
            abs(
                energy["actual_balance_J"]
                - energy["tangent_error_J"]
                - energy["geometry_error_J"]
            )
            < 1e-9,
            "energy accounting",
        )
    ensure(abs(d["peak_drop_mm"] - max(x[1] for x in rows)) < 1e-6, "drop")


def export(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError("use separate directory")
    dst.mkdir(parents=True, exist_ok=True)

    def save(k, x):
        (dst / (k + ".json")).write_text(json.dumps(x, allow_nan=False) + "\n")

    index = {}
    for p in sorted([*src.glob("dip-*.json"), *src.glob("stand-*.json")]):
        key = p.stem
        d = load(src, key)
        validate(d)
        index[key] = {k: v for k, v in d.items() if k not in ("columns", "trace")}
        if (
            d["mode"]
            in (
                "original",
                "upright",
                "momentum",
                "gravity",
                "motion",
                "damped",
                "damped_motion",
            )
            or d["success"]
        ):
            save(key, d)
        if (src / ("momentum-" + key + ".json")).exists():
            details = load(src, "momentum-" + key)
            if d["task"] == "dip" and (
                d["mode"] in ("original", "upright", "momentum") or d.get("discrete")
            ):
                details.pop("poses_deg")
                details.pop("pose_columns")
                save("momentum-" + key, details)
    for ms in ("0.5", "0.25"):
        name = "load-damped_motion-" + ms + "-discrete"
        obj = load(src, name)
        obj["columns"] = obj["columns"][:4] + obj["columns"][7:]
        obj["trace"] = [row[:4] + row[7:] for row in obj["trace"]]
        save(name, obj)
    save("directions", load(src / "direction", "directions"))
    save("results", index)
    save("reserve", load(src, "reserve"))
    save("replays", [load(src, p.stem) for p in sorted(src.glob("replayed-*.json"))])


def match(runs):
    ensure(
        set(runs)
        == {f"{a}-{b}" for a in ("feedback", "open") for b in ("sample", "synergy")},
        "four trials",
    )
    for r in runs.values():
        ensure(
            r["valid"] == len(r["trace"]) == 30
            and r["reason"] == "probe_end"
            and r["peak_side_J"] <= 1e-9,
            "probe length or energy",
        )
        ensure(
            abs(r["peak_drop_mm"] - max(row[1] for row in r["trace"])) < 1e-8,
            "probe drop",
        )
    for i, rows in enumerate(zip(*(r["trace"] for r in runs.values()), strict=True), 1):
        ensure(all(row[0] == i * 10 and row[5] > 0 for row in rows), "probe clock")
        rms = [row[3] for row in rows]
        ensure(min(rms) > 0 and max(rms) - min(rms) < 1e-9, "matched amplitude")


def review(folder):
    match(load(folder, "directions")["runs"])
    cases = load(folder, "results")
    for key, r in cases.items():
        if (
            r["mode"]
            in (
                "original",
                "upright",
                "momentum",
                "gravity",
                "motion",
                "damped",
                "damped_motion",
            )
            or r["success"]
        ):
            d = load(folder, key)
            validate(d)
            ensure(
                r == {k: v for k, v in d.items() if k not in ("trace", "columns")},
                "header",
            )
        if r["task"] == "dip" and (
            r["mode"] in ("original", "upright", "momentum") or r.get("discrete")
        ):
            q = load(folder, "momentum-" + key)
            ensure(len(q["trace"]) == d["valid"], "momentum length")
            H = 0.0
            for i, current in enumerate(q["trace"]):
                ensure(
                    current[0] == 10 * (i + 1)
                    and abs(current[1] - H - current[3] - current[4]) < 1e-7,
                    "pitch impulse",
                )
                H = current[1]
    for ms in ("0.5", "0.25"):
        suffix = "damped_motion-" + ms + "-discrete"
        final = load(folder, "dip-" + suffix)
        ensure(
            final["discrete"]
            and final["horizon"] == 150
            and final["valid"] <= 150
            and final["success"]
            and final["stop_ms"] == 10 * final["valid"],
            "original deadline",
        )
        peaks = load(folder, "momentum-dip-" + suffix)[
            "final_50_peak_knee_hip_speed_drift"
        ]
        ensure(
            all(
                0 <= u < v for u, v in zip(peaks, [0.30, 0.35, 0.5, 0.10], strict=True)
            ),
            "endpoint recovery",
        )
        forces = load(folder, "load-" + suffix)
        ensure(
            len(forces["trace"]) == final["valid"]
            and forces["ms"] == final["ms"] == float(ms),
            "force duration",
        )
        for a, b in zip(forces["trace"], final["trace"], strict=True):
            ensure(
                a[0] == b[0]
                and abs(a[1] - b[16]) < 1e-7
                and abs(a[3] - b[14]) < 1e-7
                and 0 <= a[-1] <= 1e-7,
                "moment",
            )
        original = cases["dip-original-" + ms]
        ensure(
            original["first"]["cp_behind"] == 620
            and original["first"]["com_behind"] == 810
            and original["first"]["drift"] == 880
            and original["first"]["no_fore_r"] > 880,
            "loss order",
        )
        short = cases["dip-upright-" + ms]
        ensure(
            short["valid"] == 150 and short["lock"] == 30 and not short["success"],
            "short",
        )
        ensure(
            cases["stand-upright-" + ms]["lock"] == 150
            and cases["stand-upright-" + ms + "-frozen"]["lock"] == 150,
            "standing",
        )
        ensure(cases["stand-upright-" + ms + "-frozen"]["unchanged"], "frozen weights")
        long = cases["dip-upright-" + ms + "-h200"]
        ensure(long["valid"] > 150, "separate trial")
        ensure(
            load(folder, "dip-upright-" + ms + "-h200")["trace"][:150]
            == load(folder, "dip-upright-" + ms)["trace"],
            "paired trace",
        )
    replays = load(folder, "replays")
    ensure(bool(replays), "no replay")
    for replay in replays:
        prior = cases[replay["key"]]
        ensure(
            all(prior[k] == replay[k] for k in ("valid", "success", "reason", "lock")),
            "replay",
        )
    for axes in load(folder, "reserve").values():
        for lo, base, hi in axes.values():
            ensure(lo <= base <= hi, "reserve")
    print(len(cases), "runs checked", len(replays), "replays")
    for k, r in cases.items():
        print(k, r["valid"], r["lock"], r["reason"])


if __name__ == "__main__":
    if len(sys.argv) == 3:
        export(Path(sys.argv[1]), Path(sys.argv[2]))
    review(Path(sys.argv[-1]))
