"""Paired uninterrupted and resumed 436-channel CPU runs; report errors only."""

import json
import sys
from pathlib import Path

import numpy as np
from body_session import Session
from native_report import save


def trial(folder, lib, ms, method):
    s = Session(folder, lib, ms, 6, squat=True, method=method)
    u = s.reset()["activation"]
    cmds = [u.copy() for _ in range(6)]
    for k, a in enumerate(cmds):
        a[[k, 416 + k]] = 1 - a[[k, 416 + k]]
    for a in cmds[:2]:
        obs, *_ = s.step(a)
    saved = json.dumps(s.checkpoint(), allow_nan=False)
    uninterrupted = [s.step(a) for a in cmds[2:]]
    restored = s.reset(snapshot=json.loads(saved))
    for key in obs:
        np.testing.assert_array_equal(restored[key], obs[key])
    for k, (a, old) in enumerate(zip(cmds[2:], uninterrupted, strict=True), 3):
        b = s.step(a)
        if b[1:] != old[1:]:
            raise ValueError("metadata divergence")
        err = {}
        for key in obs:
            err[key] = np.max(abs(b[0][key] - old[0][key]))
            np.testing.assert_array_equal(b[0][key], old[0][key])
        yield dict(ms=ms, method=method, window=k, bytes=len(saved), **err)


if __name__ == "__main__":
    folder, lib, out, ms, method = sys.argv[1:]
    save(
        Path(out),
        "resume_" + ms + "_" + method,
        list(trial(Path(folder), lib, float(ms), method)),
    )
