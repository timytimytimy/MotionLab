"""Validate named, complete native panels before comparing outcomes or protecting skills."""

import csv
from dataclasses import dataclass

from motionlab.data.cohort import labels, original, training


@dataclass(frozen=True)
class PanelResult:
    cases: frozenset[str]
    passed: frozenset[str]

    def compare(self, reference):
        if not reference.cases <= self.cases:
            raise ValueError("Candidate does not cover all baseline conditions")
        seen = self.passed & reference.cases
        return {
            "cases": len(reference.cases),
            "baseline": len(reference.passed),
            "success": len(seen),
            "retained": len(seen & reference.passed),
            "lost": len(reference.passed - seen),
            "gained": len(seen - reference.passed),
        }


def clean_results(path, cases, names, *, goal=400, period=461):
    """Read specific named policies. Reject dropped, foreign, repeated or noisy cases."""
    allowed = frozenset(cases)
    rows = {name: {} for name in names}
    if not allowed or len(allowed) != len(cases) or not rows or len(rows) != len(names):
        raise ValueError("Expected unique case and policy names")
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["policy"]
            if name not in rows:
                continue
            key = row["case"]
            if key not in allowed or key in rows[name]:
                raise ValueError(f"Unexpected or duplicate case for {name}: {key}")
            if (
                float(row["sigma"]) != 0
                or int(row["noise_seed"]) != 0
                or int(row["feedback"]) != 1
                or int(row["shared_feedback"]) != 0
                or int(row["rep"]) != 1
                or float(row["goal_mm"]) != goal
                or int(row["period_ticks"]) != period
                or row["success"] not in ("0", "1")
                or (row["success"] == "1" and int(row["uninterrupted_ticks"]) != period)
            ):
                raise ValueError(f"Expected clean native evaluation for {name}: {key}")
            rows[name][key] = row["success"] == "1"
    results = {}
    for name, group in rows.items():
        if group.keys() != allowed:
            raise ValueError(
                f"Incomplete native panel for {name}: {len(group)}/{len(allowed)}"
            )
        results[name] = PanelResult(
            allowed, frozenset(k for k, ok in group.items() if ok)
        )
    return results


def training_baseline(path):
    """Study 53 protects successes only on the original 256 training conditions."""
    expected = labels(training(labels(original()), 256))
    return clean_results(path, expected, ["student"])["student"]
