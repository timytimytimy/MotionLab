"""Compare a native CPU run to the original CSV, without reusing its labels.

All columns, keys and output rows must agree exactly except the time column.
Pass --policy to check only the named checkpoint(s) during streaming.
"""

import argparse
import csv
import json
import math
from pathlib import Path


def read(paths):
    columns = None
    rows = {}
    for path in paths:
        with Path(path).open(newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            required = {
                "case",
                "policy",
                "seconds",
                "first_failure",
                "success",
                "uninterrupted_ticks",
                "attempt_ticks",
            }
            if not required.issubset(fields) or len(set(fields)) != len(fields):
                raise ValueError(f"Missing or duplicate fields in {path}")
            if columns is not None and fields != columns:
                raise ValueError("Inconsistent schemas across checkpoint files")
            columns = fields
            for row in reader:
                idx = row["policy"], row["case"]
                if None in row or None in row.values() or not all(idx) or idx in rows:
                    raise ValueError(f"Invalid or duplicate row {idx}")
                seconds = float(row.pop("seconds"))
                if not math.isfinite(seconds) or seconds < 0:
                    raise ValueError(f"Invalid timing for {idx}")
                rows[idx] = row
    if not rows:
        raise ValueError("Empty panel")
    return columns, rows


def compare(original, candidates, policies=()):
    schema, left = read([original])
    other, right = read(candidates)
    if schema != other:
        raise ValueError("Reference schema changed")
    if policies:
        if set(policies) - {k[0] for k in left}:
            raise ValueError("Missing policy in reference")
        left = {k: v for k, v in left.items() if k[0] in policies}
    if left.keys() != right.keys():
        raise ValueError(
            f"Different panel keys: {len(left.keys()-right.keys())} missing, "
            f"{len(right.keys()-left.keys())} extra"
        )
    counts = {}
    examples = []
    for key, row in left.items():
        for column, value in row.items():
            if right[key][column] != value:
                counts[column] = counts.get(column, 0) + 1
                if len(examples) < 3:
                    examples.append((key, column, value, right[key][column]))
    return dict(
        cases=len(left),
        exact=not counts,
        changes=counts,
        examples=examples,
        hits=sum(int(r["success"]) for r in right.values()),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original", type=Path)
    p.add_argument("candidate", type=Path, nargs="+")
    p.add_argument("--policy", action="append", default=[])
    args = p.parse_args(argv)
    report = compare(args.original, args.candidate, args.policy)
    print(json.dumps(report, ensure_ascii=False))
    return int(not report["exact"])


if __name__ == "__main__":
    raise SystemExit(main())
