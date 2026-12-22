"""Build a single offline experiment viewer from the checked CSVs."""

import argparse
import json
from pathlib import Path

from check_choice import audit
from choice_paths import RESULTS, read

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    grid, chosen = audit()
    template = Path(__file__).with_name("choice_template.html").read_text()
    data = json.dumps(
        [grid, chosen, read(RESULTS / "choice_arms.csv")],
        separators=(",", ":"),
        allow_nan=False,
    )
    args.output.write_text(template.replace("/*DATA*/", data))
