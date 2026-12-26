"""Run positive and negative controls through the strict substep stop."""

import json
import sys
from pathlib import Path

from body_session import Session
from native_report import save
from squat_live import Interior, same


def check(folder, lib, ms, interior):
    cls = Interior if interior else Session
    s = cls(
        folder,
        lib,
        ms,
        10,
        squat=True,
        fiber_start="static",
        include_levator=True,
        full_domain=True,
    )
    try:
        initial = s.reset()
        action = initial["activation"].copy()
        first, stop, end, info = s.step(action)
        if not interior:
            if not stop or end or info["substep"] != 1:
                raise AssertionError("expected immediate domain failure")
            return [record(ms, "original", stop, end, info)]
        if stop or end:
            raise AssertionError(info.get("invalid_reason"))
        snap = json.loads(json.dumps(s.checkpoint(), allow_nan=False))
        rows = []
        for branch in ("fixed", "pulse"):
            if branch == "pulse":
                same(first, s.reset(snapshot=snap))
            for tick in range(2, 11):
                u = action.copy()
                if branch == "pulse" and tick == 2:
                    u[[s.names.index("vaslat_" + j) for j in "lr"]] = 1
                _, stop, end, info = s.step(u)
                if stop or end:
                    break
            if (stop, end) != (branch == "pulse", branch == "fixed"):
                raise AssertionError("branch termination")
            if stop and info["support"]:
                raise AssertionError("partial support exposed")
            rows.append(record(ms, branch, stop, end, info))
        return rows
    finally:
        s.close()


def record(ms, case, stop, end, info):
    return {
        "step_ms": ms,
        "case": case,
        "stopped": int(stop),
        "truncated": int(end),
        "steps": info["substep"],
        "time_ms": 1000 * info["time_s"],
        "reason": info.get("invalid_reason", ""),
    }


if __name__ == "__main__":
    folder, lib, dest, step = sys.argv[1:]
    out = [
        x for flag in (False, True) for x in check(Path(folder), lib, float(step), flag)
    ]
    save(Path(dest), "guard_" + step, out)
