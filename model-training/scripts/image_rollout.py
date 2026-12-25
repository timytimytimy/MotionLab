"""Short paired CPU diagnostic. Do not mix checkpoints across ROM variants."""

import sys
from pathlib import Path

import numpy as np
from body_session import Session
from native_report import save


def test(folder, lib, ms):
    reference = []
    command = None
    for image in [False, True]:
        s = Session(
            folder,
            lib,
            ms,
            10,
            squat=True,
            include_levator=True,
            fiber_start="static",
            lumbar_image=image,
        )
        try:
            obs = s.reset()
            u = obs["activation"].copy()
            if len(u) != 438:
                raise ValueError("controls")
            if image:
                np.testing.assert_array_equal(u, command)
            else:
                command = u.copy()
            for k in range(10):
                obs, stop, end, info = s.step(u)
                if stop or end != (k == 9):
                    raise RuntimeError(info)
                if not image:
                    reference.append((obs, info["support"]))
                    continue
                prev, support = reference[k]
                if support != info["support"]:
                    raise ValueError("support changed")
                for name, val in obs.items():
                    np.testing.assert_array_equal(prev[name], val)
                diag = info["diagnostic"]
                yield {
                    "ms": ms,
                    "tick": k + 1,
                    "substep": info["substep"],
                    "peak_diff": max(abs(prev[n] - v).max() for n, v in obs.items()),
                    "margin_deg": np.rad2deg(diag["lumbar_margin_rad"]),
                    "stops": diag["lumbar_stops"],
                    "residual_deg": np.rad2deg(diag["lumbar_coupling_rad"]),
                }
        finally:
            s.close()


if __name__ == "__main__":
    save(
        Path(sys.argv[3]),
        "native_image",
        [r for ms in [1, 0.5, 0.25] for r in test(Path(sys.argv[1]), sys.argv[2], ms)],
    )
