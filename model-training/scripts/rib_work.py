"""Replay saved excitations and compare pre-step normal power to measured gap increments."""

import argparse
import json
from pathlib import Path

import numpy as np
from rib_native import RibTrial


def replay(folder, ms):
    e = RibTrial(posture="girdle", ms=ms, horizon=150)
    key = f"feedback-{ms}-native"
    try:
        with np.load(folder / (key + ".npz")) as z:
            obs, commands = z["obs"], z["commands"]
        o, _ = e.reset(seed=7)
        np.testing.assert_array_equal(obs[0], o)
        c = e.session.clock
        gaps = [c.gaps]
        invalid = c.invalid

        def record(m, d, k):
            stop = invalid(m, d, k)
            if stop:
                raise ValueError("unexpected failure in replay")
            gaps.append(c.gaps)
            return stop

        c.invalid = record
        for ix, u in enumerate(commands, 1):
            o, _, end, cut, info = e.step(u)
            if not info["valid_transition"] or end or cut != (ix == 150):
                raise ValueError("termination")
            np.testing.assert_array_equal(o, obs[ix])
        if e.lock != 150 or len(gaps) != 1 + round(1500 / ms):
            raise ValueError("incomplete")
        data = []
        for t, s, g, f, v in e.surface.rows:
            k = round(t / ms)
            j = "lr".index(s)
            if abs(gaps[k][j] - g) > 1e-9:
                raise ValueError("phase")
            dx = (gaps[k + 1][j] - gaps[k][j]) * 0.001
            data.append([t, j, g, f, v, f * v * ms * 0.001, f * dx])
        arr = np.array(data).reshape(-1, 7)
        summary = {
            "ms": ms,
            "ticks": e.lock,
            "contacts": len(arr),
            "pre_J": float(arr[:, 5].sum()),
            "gap_J": float(arr[:, 6].sum()),
            "in_J": float(np.maximum(0, arr[:, 6]).sum()),
            "out_J": float(np.minimum(0, arr[:, 6]).sum()),
            "segments": [],
        }
        for lo in range(0, 1500, 100):
            seg = arr[(arr[:, 0] >= lo) & (arr[:, 0] < lo + 100)]
            summary["segments"].append(
                [lo, lo + 100, len(seg), float(seg[:, 5].sum()), float(seg[:, 6].sum())]
            )
        print({k: v for k, v in summary.items() if k != "segments"}, flush=True)
        np.save(folder / (key + "-power.npy"), arr)
        (folder / (key + "-power.json")).write_text(
            json.dumps(summary, allow_nan=False, indent=2) + "\n"
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    a = p.parse_args()
    replay(a.folder, a.ms)
