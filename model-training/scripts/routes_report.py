"""Compact derived evidence, no donor coordinates or XML."""

import csv
import json
import sys
from pathlib import Path
from statistics import mean


def report(root, out):
    out.mkdir(exist_ok=True, parents=True)

    def rows(name):
        return list(map(json.loads, (root / name).read_text().splitlines()))

    def table(name, headers, data):
        with (out / name).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(headers.split())
            w.writerows(data)

    def mm(x):
        return round(x * 1000, 5) if x is not None else ""

    inv = rows("inv8")
    side = json.loads((root / "side8").read_text())
    neutral = side["neutral"]
    if len(inv) != 416 or len(neutral) != 416:
        raise ValueError("coverage")
    paths = []
    audit = []
    wrap = []
    for x in inv:
        name = x["name"]
        src = x["ref"] or {}
        points = x["points"]
        host = ">".join(p[1] for p in points)
        ref = ">".join(
            {"MovingPathPoint": "M:", "ConditionalPathPoint": "C:", "PathPoint": ""}[
                p[0]
            ]
            + p[1]
            for p in src.get("points", [])
        )
        flags = x["flags"].copy()
        if max(neutral[name]) < 0:
            flags.append("opposite")
        s = x["scan"]
        if any(v < 0 for v in s["clearances"]):
            flags.append("inside")
        paths.append(
            [
                name,
                host,
                src.get("name", ""),
                ref,
                ">".join(x["dn_owners"]) if "dn-chain" in flags else "=",
                "|".join(flags),
            ]
        )
        local = dict(x["local"])
        audit.append(
            [
                name,
                mm(local.get(0)),
                mm(local.get(-1)),
                mm(max([v for j, v in x["local"] if j > 0], default=None)),
                mm(x["dn_delta"]),
                mm(min(neutral[name])),
                mm(max(neutral[name])),
                mm(s["lo"]),
                mm(s["hi"]),
                s["max_nodes"],
                s["switches"],
                mm(s["step"]),
                s["axis"],
            ]
        )
        for j, (k, g, b, shape, site, r) in enumerate(x["wraps"]):
            wrap.append([name, k, g, b, shape, site, mm(r), mm(s["clearances"][j]), ""])
        for obj, shape, span in src.get("wraps", []):
            wrap.append([name, "", obj, "", shape, "", "", "", span or "default"])
    table("paths.csv", "channel host reference source second flags", paths)
    table(
        "audit.csv",
        "channel origin_mm insertion_mm via_max_mm second_max_mm min_side_mm max_side_mm min_L_mm max_L_mm nodes_max node_changes max_step_mm axis",
        audit,
    )
    table(
        "wraps.csv",
        "channel after_site_index object body type side_site radius_mm clearance_mm reference_range",
        wrap,
    )
    moving = rows("moving8")
    frames = [x for x in rows("frames8") if isinstance(x, dict)]
    data = [x for x in moving if "mode" in x] + frames
    data.extend(dict(mode="sides", **x) for x in side["paired"])
    data.extend(
        dict(mode="base", **x)
        for x in rows("torso.r7")
        if x["name"].startswith("LTpT_T12")
    )
    agg = []
    for mode, n in sorted({(x["mode"], x["name"]) for x in data}):
        rr = [v for v in data if v["mode"] == mode and v["name"] == n]
        if len(rr) != 5:
            raise ValueError(n)
        peak = max(rr, key=lambda v: v["arm_error"])
        agg.append(
            [
                mode,
                n,
                mm(mean(abs(v["L"][0] - v["L"][1]) for v in rr)),
                mm(mean(v["arm_error"] for v in rr)),
                mm(peak["arm_error"]),
                peak["axis_error"],
                peak["p"],
            ]
        )
    table(
        "ablation.csv",
        "mode channel mae_L_mm mean_max_arm_mm peak_arm_mm axis pose",
        agg,
    )
    limits = json.loads((root / "limits8").read_text())
    sweep = limits.pop("shoulder")
    table(
        "elevation.csv",
        "degrees stock_mm moving_mm source_mm stock_L_mm moving_L_mm source_L_mm",
        [
            [
                v["deg"],
                *[mm(v[k]) for k in ("native", "moving", "source")],
                *map(mm, v["L"]),
            ]
            for v in sweep
        ],
    )
    stance = []
    for mode in ("shoulder", "abdomen", "both", "unified", "sides"):
        r = rows(mode + ".s8")
        if len(r) != (6 if mode in ("unified", "sides") else 1):
            raise ValueError(mode)
        for x in r:
            x.pop("trace", None)
            stance.append(x)
    reach = rows("reach8")
    for v in reach:
        v.pop("pose")
        v["blockers"] = []
        if not v["success"]:
            v["blockers"].append("solver")
        if v["peak_contact_mm"] > 0:
            v["blockers"].append("inspect_overlap")
        if v["donor_min_mm"] < 0:
            v["blockers"].append("outside_length_support")
        if v["max_range_excess"] > 0:
            v["blockers"].append("joint_limit")
        v["blockers"].append("loaded_contact_unverified")
    limits.update(
        domain=side["domain"],
        work=[x for x in moving if "mode" not in x],
        stance=stance,
        reach=reach,
    )
    (out / "checks.json").write_text(
        json.dumps(limits, indent=2, allow_nan=False) + "\n"
    )
    contacts = rows("l.f8") + rows("r.f8")
    table("slip.csv", " ".join(contacts[0]), [list(x.values()) for x in contacts])


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
