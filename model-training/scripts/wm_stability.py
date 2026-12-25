"""Cross-check directional signs without changing the model or the commands."""

import csv
import sys
from pathlib import Path

from native_report import save
from wm_direction import physical


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def report(out):
    for row in read(out / "gradients.csv"):
        r = dict(row)
        values = [float(row["physical"])]
        for label in ("0.5_0.001", "0.25_0.001", "1_0.0005"):
            data = read(out / ("check_" + row["group"] + "_" + label + ".csv"))
            a, b = [t for t in data if t["tick"] == row["tick"]]
            if (
                a["sign"] != "-1"
                or b["sign"] != "1"
                or a["h"] != b["h"]
                or not all(int(t["contact"]) for t in data)
            ):
                raise ValueError("invalid comparison")
            k = row["channel"]
            val = (float(b[k]) - float(a[k])) / (2 * float(a["h"]))
            r["fd_" + label] = val
            values.append(val)
        r["consistent_sign"] = int(min(values) > 0 or max(values) < 0)
        yield r


if __name__ == "__main__":
    if len(sys.argv) == 2:
        out = Path(sys.argv[1])
        save(out, "stability", list(report(out)))
    else:
        root, out, folder, lib, g, ms, pulse = sys.argv[1:]
        save(
            Path(out),
            "check_" + g + "_" + ms + "_" + pulse,
            list(physical(Path(root), Path(folder), lib, g, float(ms), float(pulse))),
        )
