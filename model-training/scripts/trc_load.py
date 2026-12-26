import sys
from pathlib import Path

import numpy as np
from native_report import save
from squat_clock import SquatClock
from trc_equipment import Shaft
from trc_rig import FRAMES, Rig
from trc_session import Probe


def hand_gap(m, d):
    import mujoco as mj
    from trc_grasp import hand

    sides = [
        np.array([g for g in np.flatnonzero(m.geom_contype) if hand(m, g) == s])
        for s in "rl"
    ]
    a, b = sides
    near = (
        np.linalg.norm(d.geom_xpos[a, None, :] - d.geom_xpos[b], axis=2)
        - m.geom_rbound[a, None]
        - m.geom_rbound[b]
    )
    return 1000 * min(
        [0.02]
        + [
            mj.mj_geomDistance(m, d, a[i], b[j], 0.02, None)
            for i, j in zip(*np.where(near < 0.02), strict=True)
        ]
    )


def evaluate(folder, lib, source, path, dest, mass, windows):
    gear = Shaft(mass, blades="--thorax-only" not in sys.argv)
    rig = Rig(folder, lib, source, thumb=True, equipment=gear)
    p = Probe(rig, path)
    result = []
    for f in FRAMES:
        for launch in [0.0, 0.5]:
            gear.launch = launch
            p.clock = SquatClock(folder)
            state = p.reset(f, windows)
            initial_gap = hand_gap(rig.m, rig.d)
            act = state[-428:].copy()
            for k in range(windows):
                x, term, trunc, info = p.step(act)
                recent = gear.history[-info["ticks"] :]
                if not term:
                    feet = p.clock.rows[-2:]
                    np.testing.assert_allclose(
                        info["support_Ns"],
                        sum(z["impulse_Ns"] for z in feet),
                        rtol=0,
                        atol=1e-9,
                    )
                import mujoco as mj

                end = mj.MjData(rig.m)
                end.qpos[:] = rig.d.qpos
                mj.mj_fwdPosition(rig.m, end)
                row = {
                    "start_cross_mm": initial_gap,
                    "end_cross_mm": hand_gap(rig.m, end),
                    "max_positive_gap_mm": max(z["remote_mm"] for z in recent),
                    "margin_mm": max(z["margin_mm"] for z in recent),
                    "min_rear_N": min(z["min_rear_N"] for z in feet)
                    if not term
                    else "",
                    "coupling_rad": p.clock.last["lumbar_coupling_rad"]
                    if not term
                    else "",
                    "frame": f,
                    "mass": mass,
                    "launch": launch,
                    "window": k + 1,
                    "ticks": len(recent),
                    "support_Ns": info["support_Ns"],
                    "load_Ns": sum(z["fz"] for z in recent) * 0.0005,
                    "peak_depth_mm": max(z["depth_mm"] for z in recent),
                    "root_mm": (x[2] - state[2]) * 1000,
                    "bar_mm": recent[-1]["bar_mm"],
                    "error_Ns": max(z["error_Ns"] for z in recent),
                    "parts": " ".join(
                        sorted(set(" ".join(z["parts"] for z in recent).split()))
                    ),
                    "terminated": term,
                    "truncated": trunc,
                    "reason": info["reason"],
                }
                result.append(row)
                if term or trunc:
                    break
            print(row, flush=True)
            save(dest, "load_" + str(mass), result)


if __name__ == "__main__":
    evaluate(*map(Path, sys.argv[1:6]), int(sys.argv[6]), int(sys.argv[7]))
