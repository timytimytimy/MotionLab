"""Cross-pose comparisons are prohibited. Use a matched fixed-force baseline."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save


def load(folder, prefix, mode, ms):
    with (folder / f"{prefix}_{mode}_{ms}.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = {(r["side"], int(r["from_ms"])): r for r in rows}
    if len(rows) != 6 or set(out) != {(s, t) for s in "rl" for t in (0, 10, 90)}:
        raise ValueError("incomplete")
    for r in rows:
        if (
            r["mode"] != mode
            or float(r["ms"]) != float(ms)
            or int(r["to_ms"]) != (10 if r["from_ms"] == "0" else 100)
        ):
            raise ValueError("metadata")
    return out


def compare(folder, prefix):
    for ms in ["1", "0.5", "0.25"]:
        base = load(folder, prefix, "fixed", ms)
        for mode in ["shear", "midpoint", "reserve"]:
            data = load(folder, prefix, mode, ms)
            for key, r in data.items():
                b = base[key]
                for name in [
                    "initial_contacts",
                    "candidate_contacts",
                    "dz_mm",
                    "roll_deg",
                    "pitch_deg",
                ]:
                    if r.get(name) != b.get(name):
                        raise ValueError("unmatched reset")

                def delta(name, r=r, b=b):
                    return float(r[name]) - float(b[name])

                act = delta("actual_y")
                target = delta("target_y")
                if not np.isfinite([act, target]).all() or not target:
                    raise ValueError("delta")
                yield {
                    "ms": ms,
                    "mode": mode,
                    "side": key[0],
                    "from_ms": key[1],
                    "target_delta_N": target,
                    "measured_delta_N": act,
                    "error_N": act - target,
                    "absolute_offset_N": float(r["actual_y"]) - float(r["target_y"]),
                    "positive_support": int(
                        min(float(b["min_z"]), float(r["min_z"])) > 0
                    ),
                }


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save(folder, "delta", list(compare(folder, sys.argv[2])))
