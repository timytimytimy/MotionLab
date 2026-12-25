"""Compress CPU 10 logs; retain counterexamples and solver failures."""

import csv
import json
import sys
from pathlib import Path


def report(root, dest):
    dest.mkdir(exist_ok=True, parents=True)

    def read(name, n):
        rows = list(map(json.loads, (root / name).read_text().splitlines()))
        if len(rows) != n:
            raise ValueError((name, len(rows), n))
        return rows

    def save(name, rows):
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (dest / (name + ".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f, keys, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                        if isinstance(v, (list, dict))
                        else v
                        for k, v in row.items()
                    }
                )

    save("joints", read("joints10", 126))
    seg = read("source10", 1000)
    segments = []
    for n, b in sorted(set((r["axis"], r["body"]) for r in seg)):
        v = [x for x in seg if x["axis"] == n and x["body"] == b]
        if len(v) != 25:
            raise ValueError(n)
        segments.append(
            dict(
                axis=n,
                body=b,
                source=v[0].get("source_range"),
                host=v[0].get("host_range"),
                mm=max(x["err"][0] for x in v),
                deg=max(x["err"][1] for x in v),
                mm_per_rad=max(x.get("linear", 0) for x in v)
                if "linear" in v[0]
                else None,
                rad_per_rad=max(x.get("angular", 0) for x in v)
                if "angular" in v[0]
                else None,
            )
        )
    save("segments", segments)
    rows = read("exact10c", 1496)
    checks = []
    for g, s, m in sorted(set((r["group"], r["side"], r["mode"]) for r in rows)):
        v = [r for r in rows if (r["group"], r["side"], r["mode"]) == (g, s, m)]
        checks.append(
            dict(
                group=g,
                side=s,
                mode=m,
                count=len(v),
                mm=max(x["error"][0] for x in v),
                deg=max(x["error"][1] for x in v),
                worst_angle_input=max(v, key=lambda x: x["error"][1])["q"],
                **{
                    k: max(x[k] for x in v)
                    for k in ["linear_mm", "angular", "torque_Nm"]
                },
            )
        )
    save("paired", checks)
    rows = read("transfer10", 544)
    save("limits", [r for r in rows if r["test"] == "limits"])
    save("transmission", [r for r in rows if r["test"] == "muscles"])
    save("sign", [r for r in rows if r["test"] == "sign"])
    save(
        "inside",
        [
            dict(
                name=k,
                host_mm=rows[-1]["old"].get(k),
                candidate_mm=rows[-1]["new"].get(k),
            )
            for k in sorted(rows[-1]["old"].keys() | rows[-1]["new"].keys())
        ],
    )
    evidence = []
    for file, n in [("straight10", 11), ("refine10", 201), ("ik10", 11)]:
        for i, r in enumerate(read(file, n)):
            v = [
                x
                for x in rows
                if x["test"] == "grip" and abs(x["h"] - r["height_m"]) < 1e-8
            ]
            if file == "refine10":
                if (
                    len(v) != 2
                    or abs(max(x["old_mm"] for x in v) - r["peak_grip_mm"]) > 1e-6
                ):
                    raise ValueError(i)
                r["replay_mm"] = max(x["new_mm"] for x in v)
            evidence.append(
                dict(
                    run=file,
                    **{
                        k: r[k]
                        for k in [
                            "height_m",
                            "success",
                            "peak_foot_mm",
                            "peak_grip_mm",
                            "axis_deg",
                            "max_range_excess",
                            "donor_min_mm",
                            "shin_gap_mm",
                            "peak_contact_mm",
                        ]
                    },
                    gap_mm=r.get("gap_mm", r.get("pair_min_mm")),
                    shoulder_rot=r["pose"][8],
                    elbow=r["pose"][9],
                    replay_mm=r.get("replay_mm"),
                )
            )
    save("reach", evidence)
    traces = []
    for r in read("grip10", 8):
        for x in r["trace"]:
            if x["t"] % 50 == 0 or x["t"] == 990:
                traces.append(dict(side=r["side"], kg=r["kg"], ms=r["ms"], **x))
    save("grip", traces)
    fiber = read("fiber10", 1440)
    stats = []
    for n in sorted(set(r["name"] for r in fiber)):
        v = [r for r in fiber if r["name"] == n]
        stats.append(
            dict(
                name=n,
                slack_delta_mm=v[0]["slack_delta_mm"],
                **{
                    m + "_" + str(t) + "ms_N": max(
                        abs(r["ref_N"] - r["model_N"])
                        for r in v
                        if r["mode"] == m and r["ms"] == t
                    )
                    for m in sorted(set(r["mode"] for r in v))
                    for t in (1, 1000)
                },
            )
        )
    save("fiber", stats)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:3]))
