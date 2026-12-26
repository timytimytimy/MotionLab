"""Matched open-loop controls at the original failure horizon, no posture writes."""

import argparse
import json
from pathlib import Path

import numpy as np
from rib_backward import DiscreteTrial
from rib_compare import inspect


def split(u, mask, mode):
    if mode == "all":
        return u.copy()
    if mode == "omit":
        return np.where(mask, 0.0, u)
    if mode == "only":
        return np.where(mask, u, 0.0)
    raise ValueError("mode")


def run(src, folder, ms, brake):
    label = ("brake" if brake else "free") + str(ms)
    key = ("brake-markers-intent-" if brake else "shallow-intent-") + str(ms)
    with np.load(src / (key + ".npz")) as z:
        cmd = z["commands"]
    ref = json.loads((src / (key + ".json")).read_text())
    with np.load(folder / (label + ".npz")) as z:
        u = np.vstack((cmd, z["applied"]))
        target = int(z["step"])
    if target != ref["failure"]["rejected_step"] or len(u) != ref["valid"] + 1:
        raise ValueError("unmatched commands")
    env = DiscreteTrial(posture="girdle", task="shallow", ms=ms, horizon=150)
    try:
        results = {}
        for mode in ["all", "omit", "only"]:
            env.reset(seed=7)
            mask = inspect(env)
            c = env.session.clock
            f = env.surface
            rows = []
            cause = "prefix_end"
            for x in u:
                _, _, end, cut, r = env.step(split(x, mask, mode))
                if r["valid_transition"]:
                    rows.append(
                        [
                            env.elapsed * 10,
                            1000 * (env.z0 - env.com[2]),
                            *c.gaps,
                            r["slip_m"] * 1000,
                            abs(r["momentum_error_Ns"]),
                        ]
                    )
                if end or cut:
                    cause = r["reason"]
                    break
            count = len(f.history)
            if count != c.steps:
                raise ValueError("step count")
            if cause == "invalid predicted shoulder gap":
                np.testing.assert_allclose(c.gaps, f.gaps * 1000, atol=1e-8, rtol=0)
            if mode == "all":
                if cause != ref["reason"] or count + 1 != target:
                    raise ValueError("failure mismatch")
                np.testing.assert_allclose(
                    np.array(rows)[:, 1],
                    np.array(ref["trace"])[:, 1],
                    rtol=0,
                    atol=1e-7,
                )
            # Joint-range veto precedes the regular end-boundary mesh query.
            # Re-evaluate the physical endpoint instead of reusing the penultimate gap.
            last = c.rib_gap(env.session.live.boundary[1].qpos)
            print("end", cause, count, last, c.gaps, flush=True)
            work = f.audit(last, count)
            out = {
                "reason": cause,
                "steps": count,
                "stop_ms": count * ms,
                "changed_channels": int(mask.sum())
                if mode == "omit"
                else int((~mask).sum())
                if mode == "only"
                else 0,
                "last_gap_mm": list(last),
                "min_mm": c.rib_gap.minimum.tolist(),
                "peak_positive_J": f.peak,
                "balance_J": work,
                "max_vertical_error_Ns": max(row[5] for row in rows),
                "last_drop_mm": rows[-1][1],
                "columns": [
                    "ms",
                    "drop_mm",
                    "left_mm",
                    "right_mm",
                    "slip_mm",
                    "abs_error_Ns",
                ],
                "trace": rows,
            }
            print(
                label,
                mode,
                {k: v for k, v in out.items() if k not in ("trace", "columns")},
                flush=True,
            )
            results[mode] = out
        (folder / ("ablate-" + label + ".json")).write_text(
            json.dumps(results, allow_nan=False) + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, choices=[0.5, 0.25], default=0.5)
    p.add_argument("--brake", action="store_true")
    a = p.parse_args()
    run(a.src, a.folder, a.ms, a.brake)
