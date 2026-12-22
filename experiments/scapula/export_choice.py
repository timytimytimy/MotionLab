"""Build a single offline experiment viewer from the checked CSVs."""

import argparse
import json
from pathlib import Path

from check_choice import audit
from check_stability import audit_stability
from choice_paths import RESULTS, read
from export_sweep import LABELS

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    grid, chosen = audit()
    cols, rows = audit_stability(grid)
    if any(r["cost"] is None for r in rows):
        raise ValueError("The four-level viewer requires a complete feasible grid")
    template = Path(__file__).with_name("choice_template.html").read_text()
    data = json.dumps(
        [
            grid,
            chosen,
            read(RESULTS / "choice_arms.csv"),
            cols,
            LABELS,
            [list(r.values()) for r in rows],
        ],
        separators=(",", ":"),
        allow_nan=False,
    )
    args.output.write_text(template.replace("/*DATA*/", data))
