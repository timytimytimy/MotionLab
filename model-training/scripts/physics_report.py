"""Summarize paired rollouts; retain truncated contact runs as failures."""

import csv
import json
import sys
from pathlib import Path

from body_variant import AC, SC


def report(root, dest):
    dest.mkdir(exist_ok=True, parents=True)

    def save(name, rows):
        with (dest / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            for row in rows:
                w.writerow(
                    {
                        k: format(v, ".9g") if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )

    ledger = []
    limits = []
    history = []
    for run in ["0_1", "1_1", "-1_1", "1_0.5", "-1_0.5", "1_1source", "1_0.5source"]:
        a = json.loads((root / ("full_" + run + ".json")).read_text())
        rows = a.pop("samples")
        direct = a.pop("direct")
        if a["duration"] != 2000 or len(rows) != 201 or len(direct) != 200:
            raise ValueError(run)
        a.pop("static")
        for axis, (seconds, peak, total) in a.pop("shoulders").items():
            limits.append(
                dict(
                    run=run,
                    axis=axis,
                    active_s=seconds,
                    peak_Nm=peak,
                    absolute_Nms=total,
                )
            )
        cols = "ms_time z_m FE_deg AC_deg gap_sample_mm delta_E_J muscle_J passive_J push_J contact_J limits_J residual_J".split()
        ledger.append(dict(run=run, **a, **dict(zip(cols, rows[-1], strict=True))))
        axes = [k + "_" + s for s in "rl" for k in SC + AC]
        for x, y in zip(rows[:-1:5], direct[::5], strict=True):
            if x[0] != y[0]:
                raise ValueError(run)
            history.append(
                dict(
                    run=run,
                    t_ms=x[0],
                    FE_deg=x[2],
                    AC_deg=x[3],
                    shoulder_FE_rad_s2=y[1],
                    muscle_FE_Nm=y[2],
                    limit_FE_Nm=y[3],
                    contact_FE_Nm=y[4],
                    all_limits_FE_rad_s2=y[5],
                    SC3_r_Nm=y[6 + axes.index("sternoclavicular_r3_r")],
                )
            )
    save("energy", ledger)
    save("limits", limits)
    save("history", history)
    trials = list(map(json.loads, (root / "trial13").read_text().splitlines()))
    if len(trials) != 2:
        raise ValueError("incomplete")
    save("candidate", trials)


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))
