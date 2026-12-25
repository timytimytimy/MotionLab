"""Paired native-constraint ablations with the same base recruitment."""

import json
import sys
from pathlib import Path

from native_shoulder import Extra, native

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    ms = float(sys.argv[3])
    for added in (False, True):
        row = native(
            folder, sys.argv[2], ms, "elliptic", 500, Extra(folder) if added else None
        )
        print(json.dumps(row, allow_nan=False), flush=True)
