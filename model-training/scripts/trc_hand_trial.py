"""Replay fitted states, checking tip order and meshes at fixed checkpoints."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from squat_clock import SquatClock
from trc_boundary import boundary
from trc_control import Drive
from trc_dynamic import run
from trc_fixture import build, surface
from trc_hand_mesh import audit
from trc_loaded_session import FRAMES, Loaded, shaft
from trc_reduced import Knee
from trc_spacing import Fit


def trial(r, p, f, dt, probe=False):
    m, d = r.m, r.d
    m.eq_data[:] = p.orig
    with np.load(
        p.folder / f"dev01_{1 + FRAMES.index(f)}.npz", allow_pickle=False
    ) as z:
        r.equipment.target_pose = shaft(z, f, r.equipment.mass)
        u = z["act"].copy()
    clock = SquatClock(r.folder)
    engine = Knee(r, "knees")
    drive = Drive()
    stream = run(
        r,
        p.spine,
        p.folder,
        f,
        dt,
        250,
        integrator=engine,
        drive=drive,
        pause=True,
        clock=clock,
    )
    if next(stream) is not None or clock.invalid(m, d, 0) or boundary(p.spine, d)[0]:
        raise ValueError("start")
    scratch = mj.MjData(m)
    scratch.qpos[:] = d.qpos
    mj.mj_fwdPosition(m, scratch)
    checks = [Fit(m, scratch, s) for s in "lr"]
    if probe:
        from trc_hand_action import pulse

        drive.accept(pulse(drive.names, u, 1))
    else:
        drive.accept(u)
    reason = ""
    spacing, extra, rod, bones, hit, foot = [], [], [], [], [], []
    window = round(10 / dt)
    for step in stream:
        t = step["tick"]
        foot.append(step["min_rear_N"])
        reason = step["axes"] or boundary(p.spine, d)[0]
        if clock.invalid(m, d, t):
            reason = reason or clock.reason
        scratch.qpos[:] = d.qpos
        mj.mj_fwdPosition(m, scratch)
        for fit, s in zip(checks, "lr"):
            fit.R = scratch.geom("bar_load").xmat.reshape(3, 3).copy()
            spacing.append(min(fit.separation()))
            extra.append(min(fit.clearance() - fit.ref))
            if reason or t % window == 0:
                a = audit(m, scratch, s)
                hit.append(a["hits"])
                bones.append(a["min_clear_mm"] or 0.0)
                rod.append(a["rod_lower_mm"])
        if reason:
            break
        if t % window == 0:
            drive.accept(u)
    stream.close()
    h = r.equipment.history
    if len(h) != t or t != round(250 / dt) and not reason:
        raise ValueError("unreported termination")
    checks = np.array(engine.rows)
    return {
        "frame": f,
        "kg": r.equipment.mass,
        "dt_ms": dt,
        "duration_ms": t * dt,
        "reason": reason,
        "together_ms": dt * sum({"l", "r", "back"} <= a["regions"] for a in h),
        "bar_mm": h[-1]["bar_mm"],
        "remote_mm": max(a["remote_mm"] for a in h),
        "depth_mm": max(a["depth_mm"] for a in h),
        "tip_spacing_mm": min(spacing),
        "worst_relative_mm": min(extra),
        "mesh_samples": len(hit),
        "mesh_hits": sum(hit),
        "bone_clear_mm": min(bones),
        "bone_rod_lower_mm": min(rod),
        "min_rear_N": min(foot),
        "solver_error": np.max(checks[:, :3]),
        "bar_error_Ns": max(a["error_Ns"] for a in h),
        "net_error_Ns": np.linalg.norm(checks[:, -3:].sum(0)),
    }


if __name__ == "__main__":
    folder, lib, source, data, out = map(Path, sys.argv[1:6])
    kg = int(sys.argv[6])
    dt = float(sys.argv[7])
    if dt not in (0.25, 0.5):
        raise ValueError("dt")
    r = build(folder, lib, source, kg)
    surface(r)
    p = Loaded(r, data / f"private_{kg}")
    rows = []
    probe = "--pulse" in sys.argv
    key = "burst" if probe else "trial"
    for f in FRAMES:
        row = trial(r, p, f, dt, probe)
        print(row, flush=True)
        rows.append(row)
        save(out, f"{key}_{kg}_{int(dt * 1000)}", rows)
