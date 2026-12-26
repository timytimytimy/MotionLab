"""Independent standard-library checks on published measurements, including rejection."""

import json
import math
import sys
from pathlib import Path


def require(test, message):
    if not test:
        raise ValueError(message)


def export(src, dest):
    """Only synthetic summaries. Remove per-muscle records from the public copy."""
    dest.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dest.resolve():
        raise ValueError("use a separate directory")
    names = ["recheck", "load-0.5"]
    for ms in ("0.5", "0.25"):
        names.extend(["native-" + ms, "feedback-" + ms + "-backward", "dip-" + ms])
    names.extend(
        "knee-" + mode for mode in ("hold", "sample", "only", "remove", "remove_ext")
    )
    names.extend(
        f"{group}-{mode}"
        for group in ("matched", "frozen")
        for mode in ("direct", "offset", "preference", "odds")
    )
    for key in names:
        p = key + ".json"
        obj = json.loads((src / p).read_text())
        if key.startswith("knee-"):
            obj["channel_count"] = len(obj.pop("muscles"))
        if key == "load-0.5":
            obj["columns"] = obj["columns"][:4] + obj["columns"][7:]
            obj["trace"] = [row[:4] + row[7:] for row in obj["trace"]]
        (dest / p).write_text(json.dumps(obj, allow_nan=False) + "\n")
    verify(dest)


def verify(folder):
    def read(key):
        data = json.loads((folder / (key + ".json")).read_text())
        json.dumps(data, allow_nan=False)
        return data

    check = read("recheck")
    for mode in ("hold", "sample", "only", "remove", "remove_ext"):
        d = read("knee-" + mode)
        require(
            d["channel_count"] == 13
            and d["max_residual"] < 1e-6
            and len(d["windows"]) == 12,
            "knee",
        )
        for x in d["windows"]:
            require(
                abs(x[5] + x[6] - x[7]) < 1e-6 and abs(sum(x[7:12]) - x[12]) < 1e-6,
                "knee balance",
            )
        if mode == "sample":
            require(
                x[0] == 113 and x[1] < 0 and not x[4] and "knee_angle_r" in d["reason"],
                "knee exit",
            )
        if mode == "remove":
            require(x[0] == 120 and x[1] > 8 and x[4], "removal")
    for ms in ("0.5", "0.25"):
        d = read("native-" + ms)
        require(
            d["ticks"] == 150 and d["force_error_N"] < 1e-6 and len(d["windows"]) == 15,
            "native run",
        )
        for row in d["windows"] + [d]:
            require(
                abs(
                    sum(
                        row[key + "_J"]
                        for key in ("position", "velocity", "acceleration")
                    )
                    - row["work_J"]
                )
                < 1e-9,
                "work",
            )
        require(
            abs(sum(w["work_J"] for w in d["windows"]) - d["work_J"]) < 1e-9
            and d["work_J"] > 0,
            "net work",
        )
        d = read("feedback-" + ms + "-backward")
        require(
            len(d["trajectory"]) == d["valid"] == 150
            and d["stable"] == sum(x[1] for x in d["trajectory"])
            and d["completed_stand"] == (d["stable"] == 150),
            "feedback",
        )
        require(
            abs(d["tangent_error_J"] + d["geometry_error_J"] - d["actual_balance_J"])
            < 1e-10
            and d["actual_balance_J"] < 0 < d["peak_balance_J"],
            "energy",
        )
        d = read("dip-" + ms)
        rows = d["trace"]
        require(
            d["goal_mm"] == 40
            and d["valid"] == len(rows) == 150
            and d["reason"] == "timeout"
            and not d["success"]
            and d["bottom"],
            "dip",
        )
        require(
            all(x[0] == i * 10 and x[8] == (i >= 43) for i, x in enumerate(rows, 1)),
            "time",
        )
        require(
            rows[42][2] >= 40
            and min(rows[42][3:5]) > math.degrees(0.35)
            and abs(max(x[2] for x in rows) - d["peak_drop_mm"]) < 1e-6,
            "depth",
        )
        require(
            not any(x[-1] for x in rows[-50:])
            and check["dip-" + ms]["endpoint_torso_rad_s"] > 0.5,
            "recovery",
        )
        print(ms, "ms", max(rows, key=lambda x: x[2])[:5], "final drop mm", rows[-1][2])
    for group in ("matched", "frozen"):
        for mode in ("direct", "offset", "preference", "odds"):
            key = group + "-" + mode
            d = read(key)
            require(
                d["valid"] == check[key]["valid"] == sum(r[1] for r in d["trace"])
                and d["stable"] == sum(r[2] for r in d["trace"]),
                "count",
            )
            if group == "matched":
                require(
                    check[key]["raw_80ms_rms"]
                    == check["matched-direct"]["raw_80ms_rms"],
                    "prefix",
                )
    loads = read("load-0.5")["trace"]
    require(
        len(loads) == 150
        and all(
            i * 10 == x[0] and len(x) == 8 and 0 <= x[-1] < 1e-7
            for i, x in enumerate(loads, 1)
        ),
        "muscle trace",
    )
    print("All summaries consistent. Recovery failed at both step sizes.")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        export(Path(sys.argv[1]), Path(sys.argv[2]))
    else:
        verify(Path(sys.argv[1]))
