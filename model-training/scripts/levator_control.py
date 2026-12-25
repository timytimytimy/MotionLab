"""Intervene on one levator only from the same serialized state."""

import json
import sys
from pathlib import Path

import numpy as np
from body_session import Session
from native_report import save


def run(folder, lib, ms):
    s = Session(
        folder, lib, ms, 3, squat=True, fiber_start="static", include_levator=True
    )
    u = s.reset()["activation"]
    if (
        s.names[-2:] != ("probe_LevatorScapulae_r", "probe_LevatorScapulae_l")
        or len(u) != 438
    ):
        raise ValueError("inventory")
    s.step(u)
    state = json.dumps(s.checkpoint(), allow_nan=False)
    results = {}
    for mode in ("direct", "restore", "r", "l"):
        if mode != "direct":
            s.reset(snapshot=json.loads(state))
        recv = []
        s.live.joint.force_observer = lambda bank, f, R, recv=recv: recv.append(
            f[-2:].copy()
        )
        inp = u.copy()
        if mode in ("r", "l"):
            inp[s.names.index("probe_LevatorScapulae_" + mode)] = 1
        obs, stop, end, _info = s.step(inp)
        if stop or end:
            raise ValueError("first interval")
        d = s.live.boundary[1]
        q = [d.joint("acromioclavicular_r1_" + side).qpos[0] for side in "rl"]
        final, stop, end, _info = s.step(u)
        if stop or not end:
            raise ValueError("second interval")
        results[mode] = np.r_[
            obs["activation"],
            q,
            np.stack(recv)[-1],
            final["qpos"],
            final["qvel"],
            final["activation"],
        ]
    np.testing.assert_array_equal(results["direct"], results["restore"])
    for j, side in enumerate("rl"):
        delta = results[side] - results["direct"]
        if (
            not delta[436 + j] > 0
            or np.count_nonzero(delta[:438]) != 1
            or delta[440 + j] <= 0
        ):
            raise ValueError("recruitment")
        yield {
            "ms": ms,
            "side": side,
            "act_delta_10ms": delta[436 + j],
            "contra_act_delta": delta[437 - j],
            "ac_delta_deg_10ms": np.degrees(delta[438 + j]),
            "force_delta_N_20ms": delta[440 + j],
            "contra_force_delta_N_20ms": delta[441 - j],
            "restore_equal": 1,
        }


if __name__ == "__main__":
    folder, lib, out, ms = sys.argv[1:]
    save(Path(out), "control_" + ms, list(run(Path(folder), lib, float(ms))))
