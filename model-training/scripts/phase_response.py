"""Read deterministic dip_train --evaluate traces. No simulation or weight loading."""

import json
import sys
from pathlib import Path

import numpy as np
from balance_review import ensure
from dip_train import TEST


def compare(ref, trial, start):
    """Compare only common valid windows. Measure the next action at load removal."""
    k = start // 10
    post = k + 5
    count = min(len(ref["actions"]), len(trial["actions"]))
    ensure(count > post, "no complete decision after removal")
    for name in ("states", "actions", "obs"):
        np.testing.assert_array_equal(ref[name][: k + 1], trial[name][: k + 1])
    x = trial["states"][:count]
    y = ref["states"][:count]
    ensure(x.shape == y.shape and x.shape[1] in (9, 11), "input layout")
    same = np.all(x[:, :2] == y[:, :2], axis=1)
    ensure(same[post], "phase changed before removal")
    keep = same & (np.arange(count) >= post)

    def delta(key, sl):
        return trial[key][:count, sl].astype(float) - ref[key][:count, sl]

    raw = delta("actions", slice(None))
    actual = np.clip(trial["actions"][:count], -1, 1) - np.clip(
        ref["actions"][:count], -1, 1
    )
    return {
        "layout": x.shape[1],
        "paired_windows": int(keep.sum()),
        "dx_mm": float(delta("metrics", 1)[post - 1]),
        "dv_mm_s": float(delta("metrics", 2)[post - 1]),
        "request_delta": raw[post].tolist(),
        "clipped_delta": actual[post].tolist(),
        "same_phase_action_rms": float(np.sqrt(np.mean(actual[keep] ** 2))),
        "next_excitation_max": float(
            abs(delta_next(ref, trial, post, 709, 1147)).max()
        ),
        "next_activation_max": float(abs(delta_next(ref, trial, post, 271, 709)).max()),
    }


def delta_next(ref, trial, post, a, b):
    return trial["obs"][post + 1, a:b] - ref["obs"][post + 1, a:b]


def review(folder):
    rows = []
    for i, (f, t) in enumerate(TEST):
        path = folder / f"test-{i}.json"
        r = json.loads(path.read_text())
        ensure((r["force_N"], r["start_ms"]) == (f, t), "test condition")
        n = r["steps"] - int(not r["valid"])
        with np.load(path.with_suffix(".npz")) as z:
            ensure(
                str(z["reason"]) == r["reason"] and len(z["actions"]) == r["steps"],
                "episode",
            )
            d = {
                name: z[name][: n + int(name in ("obs", "states"))]
                for name in ("states", "obs", "actions", "metrics")
            }
        if i == 0:
            ref = d
            continue
        rows.append(
            dict(force_N=f, start_ms=t, reason=r["reason"], **compare(ref, d, t))
        )
    return rows


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(
            "pass one or more complete deterministic evaluation directories"
        )
    for p in sys.argv[1:]:
        print(
            json.dumps(
                {"evaluation": Path(p).name, "rows": review(Path(p))}, allow_nan=False
            )
        )
