"""Independent application of the stored excitations, without the controller."""

import argparse
import json
from pathlib import Path

import numpy as np
from rib_backward import BackwardTrial, DiscreteTrial


def replay(folder, key):
    meta = json.loads((folder / (key + ".json")).read_text())
    with np.load(folder / (key + ".npz")) as z:
        obs, actions = z["obs"], z["commands"]
    if obs.shape != (len(actions) + 1, 1154) or actions.shape[1:] != (438,):
        raise ValueError("layout")
    cls = DiscreteTrial if meta.get("discrete") else BackwardTrial
    e = cls(
        posture="girdle",
        ms=meta["ms"],
        task=meta["task"],
        horizon=meta.get("horizon", 150),
    )
    try:
        x, _ = e.reset(seed=7)
        np.testing.assert_array_equal(x, obs[0])
        valid = 0
        for i, a in enumerate(actions, 1):
            o, _, t, l, r = e.step(a)
            np.testing.assert_array_equal(o, obs[i])
            if (t or l) != (i == len(actions)):
                raise ValueError("end flag")
            if r["valid_transition"]:
                row = meta["trace"][valid]
                np.testing.assert_allclose(
                    [r["support_N"], r["momentum_error_Ns"], r["slip_m"] * 1000],
                    [row[k] for k in (9, 19, 23)],
                    rtol=0,
                    atol=1e-7,
                )
                if (int(r["bottom"]), int(r["stable"])) != tuple(row[20:22]):
                    raise ValueError("task flags")
                valid += 1
        if (
            valid,
            r["success"],
            r["reason"],
            e.lock,
            e.session.clock.steps * meta["ms"],
        ) != (
            meta["valid"],
            meta["success"],
            meta["reason"],
            meta["lock"],
            meta["stop_ms"],
        ):
            raise ValueError("terminal")
        if "energy" in meta and e.surface.work(e.session.clock.gaps) != meta["energy"]:
            raise ValueError("contact energy")
        return {
            "key": key,
            "exact_observations": len(obs),
            "valid": valid,
            "success": r["success"],
            "reason": r["reason"],
            "lock": e.lock,
        }
    finally:
        e.close()


def compare(folder, short, long):
    def read(k):
        with np.load(folder / (k + ".npz")) as f:
            return f["obs"], f["commands"]

    a, u = read(short)
    b, v = read(long)
    if len(u) != 150 or len(v) <= 150:
        raise ValueError("continuation")
    # Last field is elapsed/horizon. A timed-out transition is never resumed.
    np.testing.assert_array_equal(a[:, :-1], b[: len(a), :-1])
    np.testing.assert_array_equal(u, v[: len(u)])
    return len(u)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("key")
    p.add_argument("--short")
    a = p.parse_args()
    report = replay(a.folder, a.key)
    if a.short:
        report["identical_prefix_commands"] = compare(a.folder, a.short, a.key)
    print(report, flush=True)
    (a.folder / ("replayed-" + a.key + ".json")).write_text(
        json.dumps(report, allow_nan=False) + "\n"
    )
