"""Pack audited active forces into an offline lookup table (N, not activation)."""

import argparse
import base64
import json
import math
import struct
from pathlib import Path

from check_choice import audit
from check_stability import audit_stability
from choice_paths import MASSES, SHIFTS
from export_sweep import LABELS
from render_grid import SWEEPS


def pack(folder, output):
    grid, _ = audit()
    cols, rows = audit_stability(grid)
    names = cols[-33:]
    payload = bytearray()
    seen = set()

    def add(axis, value, shift, kg, level, t, r, *forces):
        args = {"grip": 76, "flare": 75, "palm": 19, "touch": 9, "stop": 0}
        if axis.startswith("pair"):
            args["grip"] = int(axis[4:])
            args["flare"] = value
        elif axis != "core":
            args[axis] = value
        key = bytes(
            [
                *args.values(),
                int(shift + 5),
                int(kg),
                int(level),
                round(t * 100),
                round(r * 2 + 20),
            ]
        )
        assert key not in seen and len(key) == 10
        assert len(forces) == 33 and all(math.isfinite(v) and v >= 0 for v in forces)
        seen.add(key)
        payload.extend(key)
        payload.extend(struct.pack("<33f", *forces))

    for row in rows:
        add(
            "core",
            0,
            row["shift"],
            row["kg"],
            row["level"],
            row["t"],
            row["retract"],
            *[row[k] for k in names],
        )
    cases = [("core", 0, s) for s in SHIFTS] + [
        (k, v, -5) for k, vs in SWEEPS.items() for v in vs
    ]
    for key, value, shift in cases:
        for kg in MASSES:
            lines = json.loads(
                (folder / f"{key}.{value}.{shift}.{kg}.json").read_text()
            )
            assert lines
            for row in lines:
                assert row[:4] == [key, value, shift, kg]
                add(*row)
    data = {
        "names": names,
        "labels": LABELS,
        "count": len(seen),
        "data": base64.b64encode(payload).decode(),
    }
    output.write_text(
        json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    print("Packed", len(seen), "poses and constraints")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    pack(args.source, args.output)
