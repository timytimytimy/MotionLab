"""Cross loads and timesteps with online muscle allocation."""

import json
import sys
from pathlib import Path

from abdomen import mapped, reference
from spine_load import evaluate


def suite(path, ms):
    ref = reference(path)
    for mode in ("stock", "curve"):
        with mapped(ref, mode) as m:
            for kg in [0] if mode == "stock" else [0, 5, 10, 20, 40]:
                try:
                    row = evaluate(m, ms, kg, thoracolumbar=True, online=True)
                except ValueError as exc:
                    if "outside donor support" not in str(exc):
                        raise
                    row = dict(result="outside_donor", ms=ms, kg=kg, reason=str(exc))
                yield dict(mode=mode, **row)


if __name__ == "__main__":
    for r in suite(Path(sys.argv[1]), int(sys.argv[2])):
        print(json.dumps(r, allow_nan=False), flush=True)
