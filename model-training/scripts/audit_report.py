"""Compact evidence from JSONL runs. Keep incomplete coverage and no-extrapolation failures visible."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def load(p):
    with p.open() as f:
        return [json.loads(line) for line in f]


def save(path, rows):
    with path.open("w") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False, separators=(",", ":")), file=f)


def report(source, out):
    out.mkdir(exist_ok=True, parents=True)
    records = load(source / "audit6")
    if len({r["name"] for r in records}) != 416:
        raise ValueError("coverage")
    paired = {}
    for file in ("torso6", "leg6"):
        for name, angle, L, T, F, y, x, z, activation in load(source / file):
            paired.setdefault(name, []).append([angle, L, T, F, y, x, z, activation])
    with (out / "inventory.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            "name group tag same_source same_base min_m max_m r0 r1 active0 active1 T_m active_T_m fiber_m neutral_m neutral_norm passive_N bias_scale_N outside_10um paired_points donor_slack_m passive_mae peak_length_error_m".split()
        )
        for r in records:
            a, b, u, v = r["span_range"]
            n = r["name"]
            extra = [0, "", "", ""]
            if n in paired:
                p = np.array(paired[n])
                extra = [
                    len(p),
                    p[0, 2],
                    np.mean(abs(p[:, 4] - p[:, 6])),
                    np.max(abs(p[:, 1] - p[:, 5])),
                ]
            values = [
                n,
                r["group"],
                r["tag"],
                r["source_equal"],
                r["base_equal"],
                a,
                b,
                u,
                v,
                *r["active_range"],
                r["offset"],
                r["active_offset"],
                r["fiber"],
                r["length"],
                r["norm"],
                r["passive_N"],
                r["fmax"],
                not a - 1e-5 <= r["length"] <= b + 1e-5,
                *extra,
            ]
            w.writerow([f"{v:.9g}" if isinstance(v, float) else v for v in values])
    with (source / "witness6").open() as f:
        save(out / "gait.jsonl", [dict(name=k, **v) for k, v in json.load(f).items()])
    leg = load(source / "new6")
    hold = [a for a in leg if isinstance(a, list)]
    if len(hold) != 1000:
        raise ValueError("incomplete holdout")
    for s in "rl":
        save(
            out / f"holdout-{s}.jsonl",
            [
                [r[0], *[(round(v, 9) if v is not None else None) for v in r[1:]]]
                for r in hold
                if r[0].endswith("_" + s)
            ],
        )
    rows = []
    for group, data in [
        ("abdomen", load(source / "step6")),
        ("abdomen+leg", [r for r in leg if isinstance(r, dict)]),
    ]:
        if {(r["ms"], r["kg"]) for r in data} != {
            (ms, kg) for ms in (2, 1, 0.5, 0.25) for kg in (0, 5, 40)
        }:
            raise ValueError("incomplete grid")
        for r in data:
            r.pop("trace", None)
            rows.append(dict(group=group, **r))
    save(out / "steps.jsonl", rows)
    save(out / "reach.jsonl", load(source / "domain6b"))
    save(out / "wrist.jsonl", load(source / "wrist6r") + load(source / "wrist6l"))


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
