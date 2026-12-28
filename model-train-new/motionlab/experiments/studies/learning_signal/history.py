"""Reconstruct per-condition evidence from old paired rollouts, without blind data."""

import csv
import json
from collections import Counter
from pathlib import Path


def read(folder):
    cfg = json.loads((folder / "config.json").read_text())
    rows = [
        json.loads(line) for line in (folder / "curve.jsonl").read_text().splitlines()
    ]
    return cfg, rows


def history(root=Path("runs")):
    d = root / "experiments/53/data"
    with (d / "analysis53/baseline256.csv").open() as f:
        cases = {
            r["case"]: int(r["success"])
            for r in csv.DictReader(f)
            if r["policy"] == "student"
        }
    assert len(cases) == 256 and sum(cases.values()) == 94
    focus = "260-1.001-0.9954-0.9305"
    result = {}
    matching = []
    student = None
    for key in ("pair64", "legacy", "full", "raw", "terminal", "free"):
        folder = (
            root / "family/scale/cloud/returns/exp/pair64"
            if key == "pair64"
            else d / "exp" / ("53-" + key)
        )
        cfg, rows = read(folder)
        if key == "free" and len(rows) < 16:
            extra, more = read(root / "experiments/55/fetched/exp/53-resumed-free")
            assert extra["cases"] == cfg["cases"] and extra["student"] == cfg["student"]
            rows += more
        if student is None:
            student = cfg["student"]
        assert student == cfg["student"]
        assert [r["update"] for r in rows] == list(
            range(1, 65 if key == "pair64" else 17)
        )
        counts = Counter()
        hits = Counter()
        slots = {}
        for r in rows:
            assert sum(r["pair_hits"]) == r["hits"]
            for i, (index, h) in enumerate(
                zip(r["condition_ids"], r["pair_hits"], strict=True)
            ):
                case = cfg["cases"][index]
                name = {1: "prior", 0: "failed", None: "added"}[cases.get(case)]
                counts[name, h] += 1
                hits[case] += h
                if name == "failed":
                    slots[r["update"], i, case] = h
        if key != "pair64":
            matching.append(slots)
        result[key] = {
            "pairs": {
                n: [counts[n, i] for i in range(3)]
                for n in ("prior", "failed", "added")
            },
            "target": hits[focus],
            "previously_failed_with_hits": {
                k: hits[k] for k in cases if not cases[k] and hits[k]
            },
        }
    assert all(m.keys() == matching[0].keys() for m in matching)
    result["identity"] = [
        sum(len({m[k] for m in matching}) == 1 for k in matching[0]),
        len(matching[0]),
    ]
    return result


if __name__ == "__main__":
    print(json.dumps(history(), indent=2))
