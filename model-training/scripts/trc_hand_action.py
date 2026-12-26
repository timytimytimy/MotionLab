"""One legal action interval at either endpoint. No post-hoc selection or feedback."""

import sys
from pathlib import Path

import numpy as np
from native_report import save
from trc_loaded_session import FRAMES, Loaded, build, surface


def pulse(names, u, level):
    if level not in (0, 1) or len(set(names)) != 428 or u.shape != (428,):
        raise ValueError("port")
    action = u.copy()
    for n in ("RI5", "RI5_left"):
        action[names.index(n)] = level
    return action


def exercise(p, f, level):
    r = p.r
    u = p.reset(f, 25)[-428:].copy()
    names = p.names
    ids = [r.idx["mcp5_abduction_" + side] for side in "lr"]
    angles = []
    first = pulse(names, u, level)
    for i in range(25):
        _, done, end, info = p.step(first if i == 0 else u)
        angles.append(np.degrees(r.d.qpos[ids]).copy())
        if done or end:
            break
    if done == end or len(angles) < 2:
        raise ValueError("invalid pulse")
    h = r.equipment.history
    return {
        "frame": f,
        "kg": r.equipment.mass,
        "level": level,
        "ms": len(h) / 2,
        "reason": info["reason"],
        "l_10_deg": angles[0][0],
        "r_10_deg": angles[0][1],
        "l_20_deg": angles[1][0],
        "r_20_deg": angles[1][1],
        "l_end_deg": angles[-1][0],
        "r_end_deg": angles[-1][1],
        "bar_mm": h[-1]["bar_mm"],
        "together_ms": sum({"l", "r", "back"} <= t["regions"] for t in h) / 2,
        "peak_depth_mm": max(t["depth_mm"] for t in h),
        "remote_mm": max(t["remote_mm"] for t in h),
    }


if __name__ == "__main__":
    folder, lib, source, directory, out = map(Path, sys.argv[1:6])
    kg = int(sys.argv[6])
    rig = build(folder, lib, source, kg)
    surface(rig)
    p = Loaded(rig, directory / f"private_{kg}")
    rows = []
    for f in FRAMES:
        for level in [0, 1]:
            row = exercise(p, f, level)
            print(row, flush=True)
            rows.append(row)
            save(out, f"pulse_{kg}", rows)
