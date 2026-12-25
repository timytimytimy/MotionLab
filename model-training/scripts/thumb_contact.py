"""Isolate thumb versus other phalanges using native masks and materials."""

import json

from grip_audit import jig, run


def cases():
    for side in "rl":
        m = jig(side, 5, rack=True, opposition=True)
        for ms in (2, 1):
            for rack in (False, True):
                yield run(m, side, ms, rack)


if __name__ == "__main__":
    for r in cases():
        print(json.dumps(r, allow_nan=False), flush=True)
