"""Fixed command pair. Compare legacy reset, final-only equilibrium, full static recruitment."""

import sys
from pathlib import Path

import numpy as np
from body_session import Session
from native_report import save
from wm_direction import direction


def run(folder, lib, root, mode, ms):
    with np.load(root / "203.npz", allow_pickle=False) as data:
        u = data["action"][:8]
        names = data["names"]
        state = data["x"][0]
    v = direction(names, "glutes")
    h = 0.001
    s = Session(
        folder,
        lib,
        ms,
        8,
        squat=True,
        fiber_start="legacy" if mode in ("only", "except") else mode,
    )
    values = []
    for sign in (-1, 1):
        obs = s.reset()
        np.testing.assert_array_equal(s.names, names)
        np.testing.assert_array_equal(state[:271], np.r_[obs["qpos"], obs["qvel"]])
        delta = max(abs(state[271:707] - obs["activation"]))
        if mode != "static" and delta != 0:
            raise ValueError("unmatched activation")
        if mode in ("only", "except"):
            from dn_case import Case
            from fiber_fixedpoint import stationary

            c = Case(folder, lib)
            _, d, x = s.live.boundary
            np.testing.assert_array_equal(names[:416], c.names)
            L = d.actuator_length[[d.model.actuator(n).id for n in c.names]]
            candidate, _ = stationary(c, L, obs["activation"][:416])
            mask = (v[:416] > 0) == (mode == "only")
            x[mask] = candidate[mask]
        initial = s.live.boundary[2][v[:416] > 0].mean() * 1000
        trace = []
        impulse = 0.0
        for i, a in enumerate(u):
            obs, stop, end, info = s.step(a + sign * h * v if i == 0 else a)
            if stop or end != (i == 7):
                raise ValueError("guard")
            impulse += sum(r["impulse_Ns"] for r in info["support"])
            trace.append(
                [
                    obs["qpos"][2],
                    impulse,
                    min(r["min_N"] for r in info["support"]),
                    max(r["max_move_mm"] for r in info["support"]),
                ]
            )
        values.append(np.array(trace))
    fd = (values[1] - values[0]) / (2 * h)
    for i in (0, 7):
        yield {
            "mode": mode,
            "ms": ms,
            "step": i + 1,
            "initial_fiber_mm": initial,
            "start_activation_delta": delta,
            "dz": fd[i, 0],
            "dimpulse": fd[i, 1],
            "min_N": np.min(np.stack(values)[:, :, 2]),
            "max_slip_mm": np.max(np.stack(values)[:, :, 3]),
        }


if __name__ == "__main__":
    folder, lib, root, out, mode, ms = sys.argv[1:]
    save(
        Path(out),
        "glute_" + mode + "_" + ms,
        list(run(Path(folder), lib, Path(root), mode, float(ms))),
    )
