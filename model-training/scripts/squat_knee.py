"""Compare identical stimuli in bounded 438-muscle sessions. No task reward."""

import json
import sys
from pathlib import Path

import numpy as np
import opensim as osim
from native_report import save
from squat_live import Interior, same


def run(folder, lib, ms, reduced):
    s = Interior(
        folder,
        lib,
        ms,
        10,
        squat=True,
        fiber_start="static",
        include_levator=True,
        full_domain=True,
        reduced_knees=reduced,
    )
    rows = []
    try:
        start = s.reset()
        u = start["activation"].copy()
        first, stop, end, _ = s.step(u)
        if stop or end:
            raise ValueError("first window")
        snap = json.loads(json.dumps(s.checkpoint(), allow_nan=False))
        from exact_joints import Exact

        curve = Exact(folder).curves["knee_angle_beta_rotation1_l"][1]
        pulse = pulse_final = None
        for branch in ("fixed", "pulse", "replay"):
            if branch != "fixed":
                same(first, s.reset(snapshot=snap))
            record = []
            for tick in range(2, 11):
                a = u.copy()
                if branch != "fixed" and tick == 2:
                    a[[s.names.index("vaslat_" + side) for side in "lr"]] = 1
                obs, stop, end, info = s.step(a)
                _, d, _ = s.live.boundary
                knee = float(d.joint("knee_angle_l").qpos[0])
                beta = float(d.joint("knee_angle_beta_rotation1_l").qpos[0])
                # Only evaluate the reference spline inside its master domain.
                lo, hi = d.model.joint("knee_angle_l").range
                ref = (
                    curve.calcValue(osim.Vector(1, knee)) if lo <= knee <= hi else None
                )
                record.append(
                    {
                        "ms": ms,
                        "mode": "reduced" if reduced else "native",
                        "case": "fixed" if branch == "fixed" else "pulse",
                        "step": info["substep"],
                        "time_ms": 1000 * info["time_s"],
                        "knee_deg": np.degrees(knee),
                        "patella_deg": np.degrees(beta),
                        "source_deg": None if ref is None else np.degrees(ref),
                        "residual_deg": None if ref is None else np.degrees(beta - ref),
                        "peak_inverse_error": None
                        if not reduced
                        else np.max(np.array(s.live.knee.rows)[:, 1]),
                        "stopped": int(stop),
                        "truncated": int(end),
                        "reason": info.get("invalid_reason", ""),
                    }
                )
                if stop or end:
                    break
            if stop == end or (branch == "fixed" and stop):
                raise ValueError("trajectory boundary")
            if branch == "replay":
                same(obs, pulse_final)
                if record != pulse:
                    raise ValueError("restart changed trajectory")
            else:
                rows.extend(record)
                if branch == "pulse":
                    pulse, pulse_final = record, obs
        return rows
    finally:
        s.close()


if __name__ == "__main__":
    folder, lib, dest, step, mode = sys.argv[1:]
    if mode not in ("native", "reduced"):
        raise ValueError(mode)
    save(
        Path(dest),
        mode + "_" + step,
        run(Path(folder), lib, float(step), mode == "reduced"),
    )
