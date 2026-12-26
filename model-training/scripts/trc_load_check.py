"""Re-integrate private loaded starts at half the timestep. Report, never rebase."""

import numpy as np
from squat_clock import SquatClock
from trc_boundary import boundary
from trc_control import Drive
from trc_dynamic import run
from trc_reduced import Knee
from trc_rig import FRAMES
from trc_session import Probe


def check(r, f, q1, act, actual, folder):
    p = Probe(r, folder)
    r.equipment.target_pose = q1[-7:]
    name = folder / f"dev01_{FRAMES.index(f) + 1}.npz"
    with name.open("xb") as fp:
        np.savez_compressed(
            fp,
            qpos=q1[None, :-7],
            shaft=q1[-7:],
            mass=r.equipment.mass,
            frames=[f],
            act=act,
            forces=actual,
            allow_training=False,
        )
    clock = SquatClock(r.folder)
    engine = Knee(r, "knees")
    u = Drive()
    stream = run(
        r,
        p.spine,
        folder,
        f,
        0.25,
        100.0,
        integrator=engine,
        drive=u,
        pause=True,
        clock=clock,
    )
    if (
        next(stream) is not None
        or clock.invalid(r.m, r.d, 0)
        or boundary(p.spine, r.d)[0]
    ):
        raise ValueError("reset")
    np.testing.assert_allclose(r.d.qpos, q1, rtol=0, atol=1e-9)
    u.accept(act)
    forces = []
    minima = []
    reason = ""
    for z in stream:
        forces.append(z["support_N"])
        minima.append(z["min_rear_N"])
        reason = z["axes"] or boundary(p.spine, r.d)[0]
        if clock.invalid(r.m, r.d, z["tick"]):
            reason = reason or clock.reason
        if reason:
            break
        if z["tick"] % 40 == 0:
            impulse = sum(t["impulse_Ns"] for t in clock.rows[-2:])
            if abs(impulse - 0.00025 * sum(forces[-40:])) > 1e-9:
                raise ValueError("foot impulse")
            u.accept(act)
    stream.close()
    h = r.equipment.history
    if len(h) != len(forces) or not h or not reason and len(h) != 400:
        raise ValueError("length")
    p.close()
    errors = np.asarray(engine.rows)
    mom = errors[:, -3:]
    if not np.isfinite(errors).all():
        raise ValueError("solver")
    return {
        "frame": f,
        "kg": r.equipment.mass,
        "ticks": len(h),
        "reason": reason,
        "duration_ms": len(h) / 4,
        "together_ms": sum({"l", "r", "back"} <= t["regions"] for t in h) / 4,
        "end_together": {"l", "r", "back"} <= h[-1]["regions"],
        "bar_mm": h[-1]["bar_mm"],
        "max_overlap_mm": max(t["depth_mm"] for t in h),
        "max_remote_mm": max(t["remote_mm"] for t in h),
        "bar_residual_Ns": max(t["error_Ns"] for t in h),
        "body_step_error_Ns": max(np.linalg.norm(mom, axis=1)),
        "body_net_error_Ns": np.linalg.norm(mom.sum(axis=0)),
        "ground_Ns": 0.00025 * sum(forces),
        "min_rear_N": min(minima),
        "solver_check": np.max(errors[:, :3]),
        "max_foot_move_mm": max((t["max_move_mm"] for t in clock.rows), default=None),
        "max_floor_mm": max((t["floor_peak_mm"] for t in clock.rows), default=None),
    }
