"""Compare every development reset, including failures. All forces in N, torques in Nm."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_mcp_report import read
from trc_rig import FRAMES


def compare(out, folders):
    summary = []
    for label, folder in zip(
        ("original", "ordered", "minimum", "interior"), folders, strict=True
    ):
        for kg in (5, 20):
            for f in FRAMES:
                records = []
                for side in "lr":
                    data = read(folder / f"raw_{kg}_{f}_{side}.csv")
                    last = data[-1]
                    if len(data) > 500 or [float(a["ms"]) for a in data] != [
                        i / 2 for i in range(len(data))
                    ]:
                        raise ValueError("time")
                    if any(
                        int(a["kg"]) != kg
                        or int(a["frame"]) != f
                        or a["side"] != side
                        or a["reason"] != last["reason"]
                        or float(a["end_ms"]) != len(data) / 2
                        for a in data
                    ):
                        raise ValueError("sample")
                    if (not last["reason"] and len(data) != 500) or max(
                        float(a["equation_error"]) for a in data
                    ) > 1e-6:
                        raise ValueError("incomplete")
                    first = data[0]
                    if not records:
                        row = {
                            "mode": label,
                            "kg": kg,
                            "frame": f,
                            "ms": len(data) / 2,
                            "reason": last["reason"],
                        }
                    elif row["reason"] != last["reason"] or row["ms"] != len(data) / 2:
                        raise ValueError("sides")
                    records.append(last)
                    row[side + "_start_deg"] = np.degrees(float(first["q"]))
                    row[side + "_end_deg"] = np.degrees(float(last["end_q"]))
                    row[side + "_fdp5_N"] = float(first["FDP5_N"])
                    row[side + "_initial_Nm"] = float(first["muscle"])
                    row[side + "_eq_error_Nm"] = max(
                        float(a["equation_error"]) for a in data
                    )
                summary.append(row)
    save(out, "comparison", summary)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))
