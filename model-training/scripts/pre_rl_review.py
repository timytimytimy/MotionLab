"""One-command CPU review. Independent physical approval is outside this tool."""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path

import body_evidence
import d0_archive
import regression_receipt

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def exact(items, keys, expected):
    mapped = {}
    for item in items:
        key = tuple(item[k] for k in keys)
        if key in mapped:
            raise ValueError("duplicate " + str(key))
        mapped[key] = item
    if not mapped or mapped.keys() != set(expected):
        raise ValueError("evidence inventory mismatch")
    return mapped


def diagnostic(folder):
    poses = list(product(["0", "30", "60", "90"], ["2", "4"]))
    matched = []
    for w in ["610", "700", "780", "810", "900"]:
        data = exact(
            rows(folder / f"audit_{w}.csv"),
            ["chart_deg", "level", "side"],
            [(*p, s) for p in poses for s in "rl"],
        )
        if any(r["admit"] not in ("0", "1") for r in data.values()):
            raise ValueError("admit")
        matched.extend(
            (w, *p) for p in poses if all(data[*p, s]["admit"] == "1" for s in "rl")
        )
    trials = exact(
        rows(folder / "width.csv"),
        ["width", "deg", "level", "mu"],
        [(*p, mu) for p in matched for mu in ("0.5", "1")],
    )
    v = [float(r["residual_Nm"]) for r in trials.values()]
    if not all(math.isfinite(x) and x >= 0 for x in v):
        raise ValueError("invalid residual")
    return {
        "poses": len(poses) * 5,
        "bilateral": len(matched),
        "trials": len(v),
        "min_residual_Nm": min(v),
    }


def run(logs, jobs):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "scripts"), str(ROOT / "tests"), env.get("PYTHONPATH", "")]
    )

    def one(path):
        with (logs / path.stem).open("x") as f:
            p = subprocess.run(
                [sys.executable, "-m", "unittest", "-v", path.stem],
                check=False,
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
            )
        return path.stem if p.returncode else None

    with ThreadPoolExecutor(jobs) as pool:
        return list(
            filter(None, pool.map(one, sorted((ROOT / "tests").glob("test*.py"))))
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--logs", type=Path, help="review a previous run instead of executing tests"
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--body", type=Path)
    parser.add_argument("--protocol-sha")
    a = parser.parse_args()
    if bool(a.body) != bool(a.protocol_sha):
        parser.error("provide both body and frozen protocol SHA")
    a.out.mkdir(parents=True, exist_ok=False)
    logs = a.logs or Path(tempfile.mkdtemp(prefix="ml-regression-"))
    failures = [] if a.logs else run(logs, a.jobs)
    report = {
        "training_authorized": False,
        "minimum_cells": len(body_evidence.grid()),
        "regression": "incomplete",
        "body": "missing",
        "archive": "missing",
        "failed_modules": failures,
        "mode": "log_review" if a.logs else "fresh",
    }
    try:
        counts = regression_receipt.collect(logs, ROOT / "tests")
        if not failures:
            with (a.out / "regression.csv").open("w") as f:
                csv.writer(f, lineterminator="\n").writerows(
                    [("module", "passed"), *counts]
                )
            report["regression"] = {
                "modules": len(counts),
                "passed": sum(n for _, n in counts),
            }
    except (OSError, ValueError):
        print(
            "Incomplete, skipped or failed regression. Private logs:",
            logs,
            file=sys.stderr,
        )
    checks = {"cpu111": lambda: diagnostic(ROOT / "handbook" / "cpu-v111")}
    if a.body:
        checks["body"] = lambda: body_evidence.check(a.body, a.protocol_sha)
    if a.archive:
        checks["archive"] = lambda: d0_archive.audit(a.archive)
    for k, check in checks.items():
        try:
            report[k] = check()
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            d0_archive.zipfile.BadZipFile,
        ) as exc:
            report[k] = "invalid"
            print(k, exc, file=sys.stderr)
    summary = json.dumps(report, indent=2, ensure_ascii=False)
    (a.out / "review.json").write_text(summary + "\n")
    print(summary)
    return (
        0
        if (
            isinstance(report["regression"], dict)
            and isinstance(report["archive"], dict)
            and isinstance(report["cpu111"], dict)
            and isinstance(report["body"], dict)
            and report["body"]["reviewable"]
        )
        else 1
    )


if __name__ == "__main__":
    sys.exit(main())
