"""Report equal-time snapshots and cumulative absolute shoulder stop impulse."""

import json
import sys
from pathlib import Path

import numpy as np
from native_report import save


def compare(root, dst):
    summaries = []
    series = []
    for ms in ["1", "0.5", "0.25"]:
        for name in ["separate", "joint", "reserve", "economy"]:
            if name == "separate":
                a = json.loads((root / ("pair14_" + ms)).read_text().splitlines()[-1])
            else:
                a = json.loads((root / (name + ms)).read_text())
            x = np.array(a["trace"])
            if (
                x[-1, 0] != 500
                or not a["extra"]
                or a["ms"] != float(ms)
                or not np.isfinite(x).all()
            ):
                raise ValueError(name)
            summaries.append(
                dict(
                    method=name,
                    ms=ms,
                    replay_Nm=a.get("replay", ""),
                    end_mm=x[-1, 1],
                    peak_abs_mm=max(abs(x[:, 1])),
                    deg=max(x[:, 3]),
                    mm=max(x[:, 4]),
                    shoulder_Nms=sum(a["limits"].values()),
                    worst_axis=max(a["limits"], key=a["limits"].get),
                )
            )
            if ms == "1":
                series.extend(
                    dict(method=name, t_ms=t, drift_mm=z, wrist_deg=w, knee_mm=k)
                    for t, z, _, w, k, *_ in x[::5]
                )
    save(dst, "dynamic", summaries)
    save(dst, "history", series)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]))
