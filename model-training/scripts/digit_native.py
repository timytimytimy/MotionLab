"""Paired native hand jig. Keep the same open-loop probe and carriage."""

import sys
from pathlib import Path

from digit_inertia import change, fingers
from floor_grip import model, run
from native_report import save


def cases(side):
    for geo, rot, tag in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "shape_no_rotor"),
    ]:
        m = model(side, 5, wrist=True)
        assert len(list(fingers(m))) == 15
        change(m, geo, rot)
        for ms in (1, 0.5, 0.25):
            row = run(m, side, ms, hard=False, ellipse=True)
            row.pop("trace")
            yield dict(mode=tag, **row)


if __name__ == "__main__":
    save(Path(sys.argv[1]), "native_" + sys.argv[2], list(cases(sys.argv[2])))
