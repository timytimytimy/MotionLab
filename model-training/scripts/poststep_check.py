"""Check actual substeps delivered to the independent reviewer, without inventing calibration."""

import json, sys
from pathlib import Path
import numpy as np
from body_session import Session
from native_report import save


def run(folder, lib, ms):
    s = Session(
        folder, lib, ms, 4, squat=True, fiber_start="static", include_levator=True
    )
    try:
        obs = s.reset()
        u = obs["activation"]
        n = int(10 / ms)
        for k in range(1, 5):
            if k == 3:
                saved = json.loads(json.dumps(s.checkpoint(), allow_nan=False))
            old = obs
            obs, stop, end, info = s.step(u)
            seq = info["poststep_qpos"]
            if (
                stop
                or len(seq) != n
                or [i for i, _ in seq] != list(range((k - 1) * n + 1, k * n + 1))
            ):
                raise ValueError("clock")
            if set(obs) != {"qpos", "qvel", "activation"}:
                raise ValueError("observation")
            np.testing.assert_array_equal(seq[-1][1], obs["qpos"])
            if k == 3:
                orig = seq
                restored = s.reset(snapshot=saved)
                np.testing.assert_array_equal(old["qpos"], restored["qpos"])
                obs, stop, end, info = s.step(u)
                if info["poststep_qpos"] != orig:
                    raise ValueError("resume changed substeps")
            yield dict(
                ms=ms,
                tick=k,
                n=n,
                channels=len(u),
                nq=len(seq[0][1]),
                first=seq[0][0],
                last=seq[-1][0],
                distinct=len(set(x for _, x in seq)),
                terminal_match=1,
                resume_match=1 if k == 3 else None,
            )
    finally:
        s.close()


if __name__ == "__main__":
    folder, lib, out, ms = sys.argv[1:]
    save(Path(out), "clock_" + ms, list(run(Path(folder), lib, float(ms))))
