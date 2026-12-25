"""Reject any trajectory crossing a declared stop. Never promote a stop ablation."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save


def read(path, ms, deg):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [float(r["time_ms"]) for r in rows] != [0, 10, 50, 90, 99]:
        raise ValueError("grid")
    for r in rows:
        if float(r["ms"]) != ms or float(r["target"]) != deg:
            raise ValueError("identity")
        if not all(
            np.isfinite(float(v)) for k, v in r.items() if k != "worst" and v != ""
        ):
            raise ValueError("numeric")
    return rows


def report(root, out):
    for ms in (1, 0.5, 0.25):
        for deg in (30, 60, 90, 120):
            source = read(root / f"release_{deg}_{ms}.csv", ms, deg)
            end = source[-1]
            crossed = float(end["min_margin_deg"]) < 0
            if crossed != bool(end["first_cross_ms"]):
                raise ValueError("crossing")
            record = {
                "deg": deg,
                "ms": ms,
                "end_drift": end["scapula_drift_deg"],
                "limit_Nms": end["limit_Nms"],
                "crossed": int(crossed),
                "counterfactual_drift": "",
                "counterfactual_peak": "",
                "status": "physical_gap"
                if float(end["right_girdle_bound"]) > 1e-6
                else "needs_review",
            }
            if deg == 120:
                reference = read(out / f"diagnostic_{ms}.csv", ms, deg)
                if reference[:3] != source[:3]:
                    raise ValueError("unmatched pre-contact")
                record.update(
                    counterfactual_drift=reference[-1]["scapula_drift_deg"],
                    counterfactual_peak=reference[-1]["peak_limit_Nm"],
                )
            if crossed:
                record.update(status="range_violation")
            yield record


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    save(out, "gate", list(report(root, out)))
