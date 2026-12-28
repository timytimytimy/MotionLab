"""Course utilities shared by archived studies."""

import csv
import json

import numpy as np


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(float(v), 7) if isinstance(v, (float, np.floating)) else v
                    for k, v in row.items()
                }
            )


def log(folder):
    return [
        json.loads(line) for line in (folder / "log.jsonl").read_text().splitlines()
    ]


def table(folder):
    rows = sorted(read(folder / "nominal.csv"), key=lambda x: float(x["goal_mm"]))
    if len({float(r["goal_mm"]) for r in rows}) != len(rows):
        raise ValueError("Duplicate commands in verification")
    return [
        {
            k: (v if k in ("first_violation_ms", "violation") else float(v))
            for k, v in row.items()
        }
        for row in rows
    ]
