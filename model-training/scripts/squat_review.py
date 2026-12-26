"""Check paired CPU142 records without importing the simulator or private data."""

import csv
import math
import sys
from pathlib import Path


def require(ok, context):
    if not ok:
        raise ValueError(context)


def review(root, step):
    h = float(step)

    def rows(name):
        with (root / f"{name}_{step}.csv").open(newline="") as source:
            return list(csv.DictReader(source))

    raw, interior, guard = map(rows, ("original", "interior", "guard"))
    order = [("start", 1)] + [(c, t) for c in ("fixed", "pulse") for t in range(2, 11)]
    for table in (raw, interior):
        require([(r["case"], int(r["tick"])) for r in table] == order, "branch order")
        require(not table[0]["reset_axes"], "reset outside range")
        for r in table:
            require(
                float(r["step_ms"]) == h and int(r["end_ms"]) == 10 * int(r["tick"]),
                "clock",
            )
            imp = (float(r["left_N"]) + float(r["right_N"])) * 0.01
            defect = float(r["dp_z_Ns"]) - imp + float(r["weight_N"]) * 0.01
            # Nine significant figures in the CSV. Check accounting, not physical adequacy.
            require(abs(imp - float(r["floor_Ns"])) < 2e-7, "impulse")
            require(abs(defect - float(r["defect_Ns"])) < 2e-7, "momentum")
    require([r["case"] for r in guard] == ["original", "fixed", "pulse"], "controls")
    for r in guard:
        require(
            float(r["step_ms"]) == h and int(r["steps"]) * h == float(r["time_ms"]),
            "guard clock",
        )
        flags = ("0", "1") if r["case"] == "fixed" else ("1", "0")
        require((r["stopped"], r["truncated"]) == flags, "guard flags")
    digits = {p + "_flexion_" + s for p in ("md3", "md4", "md5", "pm5") for s in "lr"}
    require(raw[0]["first_outside_step"] == guard[0]["steps"] == "1", "first failure")
    require(
        set(guard[0]["reason"].split()[1:])
        == set(raw[0]["outside_axes"].split())
        == digits,
        "digits",
    )
    require(
        all(
            not r["outside_axes"] and not r["first_outside_step"] for r in interior[:10]
        ),
        "fixed limits",
    )
    require(
        float(guard[1]["time_ms"]) == 100 and not guard[1]["reason"], "fixed duration"
    )
    first = next(r for r in interior[10:] if r["first_outside_step"])
    require(first["first_outside_step"] == guard[2]["steps"], "pulse stop")
    for a, b in zip(interior[1:10], interior[10:], strict=True):
        for side in "lr":
            key = "excitation_" + side
            require(
                float(b[key]) == (1 if b["tick"] == "2" else float(a[key])),
                "pulse input",
            )
    stops = []
    for mode in ("native", "reduced"):
        table = rows(mode)
        for case in ("fixed", "pulse"):
            branch = [r for r in table if r["case"] == case]
            end = branch[-1]
            stop = float(end["time_ms"])
            require(
                [float(r["time_ms"]) for r in branch]
                == [*range(20, math.ceil(stop), 10), stop],
                "sampling",
            )
            for r in branch:
                require(
                    r["mode"] == mode
                    and float(r["ms"]) == h
                    and int(r["step"]) * h == float(r["time_ms"]),
                    "mode clock",
                )
                require(
                    int(r["stopped"]) == int(r is end and case == "pulse"),
                    "termination",
                )
                require(
                    int(r["truncated"]) == int(r is end and case == "fixed"), "horizon"
                )
                if mode == "reduced":
                    require(math.isfinite(float(r["peak_inverse_error"])), "inverse")
                    if r["stopped"] == "1":
                        require(
                            not r["source_deg"] and not r["residual_deg"],
                            "extrapolation",
                        )
                        continue
                    require(float(r["residual_deg"]) == 0, "spline")
                err = float(r["patella_deg"]) - float(r["source_deg"])
                require(abs(err - float(r["residual_deg"])) < 2e-8, "residual")
            if case == "fixed":
                require(stop == 100 and not end["reason"], "fixed comparison")
            else:
                stops.append(stop)
                if mode == "native":
                    require(
                        end["reason"] == guard[2]["reason"]
                        and end["step"] == guard[2]["steps"],
                        "native stop",
                    )
                    require(
                        "knee_angle_beta_rotation1_l" in end["reason"].split()
                        and float(end["knee_deg"]) > 0,
                        "patella",
                    )
                else:
                    require(
                        "knee_angle_l" in end["reason"].split()
                        and float(end["knee_deg"]) < 0,
                        "extension",
                    )
    require(0 < stops[0] < stops[1] < 100, "failure order")
    print(f"{step} ms, fixed 100 ms, rejected pulses at {stops} ms")


if __name__ == "__main__":
    for s in ("1", "0.5", "0.25"):
        review(Path(sys.argv[1]), s)
