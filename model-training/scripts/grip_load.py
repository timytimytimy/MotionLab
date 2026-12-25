"""Prescribed forearm carriage, passive wrist motion and opening controls."""

import json

from floor_grip import model, run


def sweep(side):
    for kg, wrist, release in [
        (5, False, True),
        (5, True, False),
        (5, True, True),
        (10, True, False),
        (10, False, False),
        (20, False, False),
        (40, False, False),
    ]:
        m = model(side, kg, wrist=wrist)
        for ms in (2, 1):
            row = run(m, side, ms, release=release)
            yield dict(kg=kg, wrist=wrist, release=release, **row)


if __name__ == "__main__":
    import sys

    for row in sweep(sys.argv[1]):
        print(json.dumps(row, allow_nan=False), flush=True)
