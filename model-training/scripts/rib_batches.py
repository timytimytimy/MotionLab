"""Check private frozen buffers. Export dimensions and summaries, never observations."""

import argparse
import json
from pathlib import Path

import numpy as np


def check(base, folder, name):
    with np.load(base / (name + ".rejected.npz")) as z:
        original = z["commands"]
    rejected = folder / (name + ".rejected.npz")
    path = folder / (name + ".npz")
    if path.exists() == rejected.exists():
        raise ValueError("mixed or missing rollout")
    with np.load(rejected if rejected.exists() else path) as z:
        if z["posture"].item() != name:
            raise ValueError("posture")
        cmd = z["commands"]
        if (
            cmd.shape[1:] != (1, 438)
            or not np.isfinite(cmd).all()
            or abs(cmd).max() > 1
        ):
            raise ValueError("actions")
        n = min(len(cmd), len(original))
        report = {
            "steps": len(cmd),
            "peak": float(abs(cmd).max()),
            "diff_by_step": np.max(abs(original[:n] - cmd[:n]), axis=(1, 2)).tolist(),
            "accepted": path.exists(),
        }
        if path.exists():
            if len(cmd) != 16 or z["observations"].shape != (16, 1, 1154):
                raise ValueError("buffer")
            np.testing.assert_array_equal(
                z["starts"].ravel(), (np.arange(16) % 8 == 0).astype(float)
            )
            if not all(
                np.isfinite(z[k]).all()
                for k in ("observations", "advantages", "returns")
            ):
                raise ValueError("nonfinite")
            report.update(
                starts=np.flatnonzero(z["starts"]).tolist(),
                returns_mean=float(z["returns"].mean()),
            )
        else:
            report.update(reason=z["reason"].item(), substep=int(z["substep"]))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("base", "native", "elastic", "output"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    result = {
        k: {s: check(a.base, getattr(a, k), s) for s in ("source", "girdle")}
        for k in ("native", "elastic")
    }
    a.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
