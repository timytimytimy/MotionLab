import json
import sys
from pathlib import Path

from leg_transfer import cross_validate, fit_tables, sample, stance

if __name__ == "__main__":
    path = Path(sys.argv[1])
    knee = path / "raj.osim"
    data = list(sample(knee))
    tables = fit_tables(data)
    for row in cross_validate(data, tables, knee=knee):
        print(json.dumps(row), flush=True)
    for row in stance(path / "lumbar.osim", tables, knee=knee, steps=(2, 1)):
        row.pop("trace", None)
        print(json.dumps(row), flush=True)
