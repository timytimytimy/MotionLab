"""Aggregate completed verbose unittest logs without publishing paths or assets."""

import csv
import re
import sys
from pathlib import Path


def summary(text):
    counts = re.findall(r"^Ran (\d+) tests? in [0-9.]+s$", text, re.M)
    if len(counts) != 1 or not int(counts[0]) or text.splitlines()[-1].strip() != "OK":
        raise ValueError("incomplete or nonpassing test module")
    return int(counts[0])


def collect(logs, tests):
    expected = sorted(tests.glob("test*.py"))
    if not expected or set(p.name for p in logs.iterdir()) != {
        p.stem for p in expected
    }:
        raise ValueError("test inventory mismatch")
    return [(p.stem, summary((logs / p.stem).read_text())) for p in expected]


if __name__ == "__main__":
    rows = collect(Path(sys.argv[1]), Path(__file__).resolve().parents[1] / "tests")
    w = csv.writer(sys.stdout, lineterminator="\n")
    w.writerow(["module", "passed"])
    w.writerows(rows)
