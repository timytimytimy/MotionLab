"""Write aggregate A/B metrics without exporting private poses or weights."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def report(root, step):
    arms = "LAB"
    logs = {
        k: [
            json.loads(line)
            for line in (root / k / "metrics.jsonl").read_text().splitlines()
        ]
        for k in arms
    }
    train = {}
    for k, rows in logs.items():
        samples = [r for r in rows if "start" in r and r["start"] < step]
        updates = [r for r in rows if r.get("update", step + 1) <= step]
        if (
            not updates
            or updates[-1]["update"] != step
            or any(
                sum(r["n"] for r in samples if r["stance"] == s) != step // 2
                for s in ("280-15", "400-30")
            )
        ):
            raise ValueError("unequal training budget")
        if any(
            not 0 <= r["kl"] <= 0.02
            or any((x > 0) != (k == "B") for x in r["change"] + r["grad"])
            for r in updates
        ):
            raise ValueError("KL or teacher gradient check failed")
        train[k] = {
            "decisions": step,
            "valid": sum(r["valid"] for r in samples),
            "range_failures": sum(
                r["reason"].startswith("joint_range") for r in samples
            ),
            "substeps": sum(
                20 * r["n"] if r["reason"] == "budget" else r["steps"] for r in samples
            ),
            "clip_pct": round(sum(r["clip"] * r["n"] for r in samples) * 100 / step, 3),
            "updates": len(updates),
            "min_proposed_kl": round(min(r["proposed"] for r in updates), 5),
            "max_proposed_kl": round(max(r["proposed"] for r in updates), 5),
            "min_enc_change": min(r["change"][0] for r in updates),
            "min_dec_change": min(r["change"][1] for r in updates),
            "max_train_ms": 10 * max(r["valid"] for r in samples),
            "train_bottoms": sum(r["bottom"] for r in samples),
            "max_kl": round(max(r["kl"] for r in updates), 6),
            "max_log_error": round(max(r["log_error"] for r in updates), 6),
            "min_fraction": min(r["fraction"] for r in updates),
            "max_fraction": max(r["fraction"] for r in updates),
            "seconds": round(
                max(r["seconds"] for r in rows if r.get("eval") == step), 2
            ),
        }
    for stance in ("165-0", "520-15"):
        runs = {}
        for n in (0, step):
            for k in arms:
                with np.load(root / k / f"{n}-{stance}.npz") as a:
                    runs[n, k] = dict(a)
                if not n:
                    for key, v in runs[n, k].items():
                        np.testing.assert_array_equal(v, runs[0, "L"][key])
        m = min(len(a["depth"]) for a in runs.values())
        for (n, k), a in runs.items():
            if not n and k != "L":
                continue
            row = next(
                r for r in logs[k] if r.get("eval") == n and r["stance"] == stance
            )
            err = np.degrees(a["errors"][:m].mean(0)).round(5)
            yield dict(
                stance=stance,
                arm=k if n else "initial",
                valid_ms=10 * row["valid"],
                peak_mm=round(row["peak"], 4),
                reason=row["reason"],
                bottom=row["bottom"],
                recovered=row["success"],
                common_ms=m * 10,
                lower_deg=err[0],
                upper_deg=err[1],
                shoulder_deg=err[2],
                **(train[k] if n else dict.fromkeys(train[k], 0)),
            )


if __name__ == "__main__":
    rows = list(report(Path(sys.argv[1]), int(sys.argv[2])))
    w = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
