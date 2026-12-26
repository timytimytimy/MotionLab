"""Reconcile CPU 135 stop reasons and aggregate signed torques. No saved states."""

import csv
import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_rig import FRAMES


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def reduce(src, prior, out):
    stats, traces = [], []
    for kg in (5, 20):
        reference = read(prior / f"session_{kg}.csv")
        if [int(t["frame"]) for t in reference] != list(FRAMES):
            raise ValueError("reference")
        for base in reference:
            f = int(base["frame"])
            for s in "lr":
                rows = read(src / f"raw_{kg}_{f}_{s}.csv")
                if len(rows) != float(base["duration_ms"]) * 2 or any(
                    z["side"] != s
                    or int(z["frame"]) != f
                    or int(z["kg"]) != kg
                    or z["reason"] != base["reason"]
                    or float(z["ms"]) != i * 0.5
                    for i, z in enumerate(rows)
                ):
                    raise ValueError("trajectory identity")
                x = {
                    k: np.array([float(z[k]) for z in rows])
                    for k in rows[0]
                    if k not in ("pad", "side", "reason")
                }
                parts = [k for k in x if k.endswith("_Nm")]
                if len(parts) != 7 or not all(np.isfinite(v).all() for v in x.values()):
                    raise ValueError("muscles")
                np.testing.assert_allclose(
                    sum(x[n] for n in parts), x["muscle"], atol=1e-8, rtol=0
                )
                if max(x["equation_error"]) > 1e-6 or max(x["reaction_error"]) > 1e-7:
                    raise ValueError("reaction")
                crossed = base["reason"] == "mcp5_abduction_" + s
                if crossed != (x["end_q"][-1] > x["upper"][-1] + 1e-8):
                    raise ValueError("exit")
                row = {
                    "kg": kg,
                    "frame": f,
                    "side": s,
                    "steps": len(rows),
                    "ms": len(rows) / 2,
                    "exit": crossed,
                    "initial_deg": np.degrees(x["q"][0]),
                    "final_deg": np.degrees(x["end_q"][-1]),
                    "contact": sum(x["fn"] > 0),
                    "peak_error_Nm": max(x["equation_error"]),
                    "peak_reaction_Nm": max(x["reaction_error"]),
                }
                for k in [
                    "muscle",
                    "normal",
                    "shear",
                    "passive",
                    "bias",
                    "inertia",
                    *parts,
                ]:
                    row[k.removesuffix("_Nm") + "_mNm"] = 1000 * x[k].mean()
                stats.append(row)
                for j in range(0, len(rows), 20):
                    block = slice(j, j + 20)
                    traces.append(
                        dict(
                            kg=kg,
                            frame=f,
                            side=s,
                            start_ms=j / 2,
                            steps=len(rows[block]),
                            deg=np.degrees(x["q"][j]),
                            **{
                                k + "_mNm": 1000 * x[k][block].mean()
                                for k in (
                                    "muscle",
                                    "normal",
                                    "shear",
                                    "passive",
                                    "bias",
                                    "inertia",
                                )
                            },
                        )
                    )
    save(out, "torque", stats)
    save(out, "windows", traces)


if __name__ == "__main__":
    reduce(*map(Path, sys.argv[1:]))
