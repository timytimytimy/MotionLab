"""Zero residual commands. Compare frozen free-hand poses through first invalid step."""

import argparse
import json
from pathlib import Path

import numpy as np
from squat_env import SquatEnv
from stand_balance import instrument


def witness(e):
    import fcl
    from rib_blade import cross, mesh

    d = e.session.clock.rib_gap.d
    np.testing.assert_array_equal(d.qpos, e.fk.qpos)
    a, X = mesh(e.m, d, "torso_geom_13")
    counts = []
    for s in "lr":
        b, Y = mesh(e.m, d, "scapula_" + s)
        r = fcl.CollisionResult()
        fcl.collide(
            a, b, fcl.CollisionRequest(num_max_contacts=1000, enable_contact=True), r
        )
        counts.append(
            sum(
                1
                for j in r.contacts
                if cross(X[j.b1], Y[j.b2]) is not None
                or cross(Y[j.b2], X[j.b1]) is not None
            )
        )
    return counts


def verify(posture, ms):
    e = SquatEnv(posture=posture, ms=ms)
    try:
        e.reset(seed=7)
        trace = instrument(e)
        clock = e.session.clock

        def row(t):
            return [
                t,
                *clock.gaps,
                *[
                    np.degrees(e.fk.joint(k + "_" + s).qpos[0])
                    for k in ("elbow_flex", "cmc_flexion")
                    for s in "lr"
                ],
                *e.com,
            ]

        rows = [row(0)]
        meta = e.session.live.joint.summary[-1]
        stable = valid = 0
        slip = momentum = 0.0
        for i in range(e.horizon):
            _, _, done, cut, info = e.step(np.zeros(438))
            valid += int(info["valid_transition"])
            stable += int(info.get("stable", False))
            slip = max(slip, info.get("slip_m", 0) * 1000)
            momentum = max(momentum, abs(info.get("momentum_error_Ns", 0)))
            t = info["substep"] * ms if not info["valid_transition"] else 10 * (i + 1)
            if info["valid_transition"]:
                rows.append(row(t))
            if done or cut:
                break
        return {
            "posture": posture,
            "ms": ms,
            "initial": meta,
            "valid": valid,
            "stable": stable,
            "peak_slip_mm": slip,
            "peak_momentum_error_Ns": momentum,
            "minimum_mm": clock.rib_gap.minimum.tolist(),
            "time_ms": t,
            "reason": info["reason"],
            "strict_pairs": witness(e)
            if info["reason"].startswith("scapula_rib")
            else [],
            "columns": [
                "ms",
                "gap_l_mm",
                "gap_r_mm",
                "elbow_l_deg",
                "elbow_r_deg",
                "cmc_l_deg",
                "cmc_r_deg",
                "com_x_m",
                "com_y_m",
                "com_z_m",
            ],
            "samples": np.round(rows, 7).tolist(),
            "first_step": trace[:2],
            "mean_acc": [
                np.mean([r["discrete_acc"] for r in trace if r["side"] == s])
                for s in "lr"
            ],
        }
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--poses", nargs="+", default=["source", "girdle", "girdle_thumb"])
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    for ms in a.ms:
        for posture in a.poses:
            result = verify(posture, ms)
            print(
                posture,
                ms,
                result["reason"],
                result["time_ms"],
                result["stable"],
                result["strict_pairs"],
                flush=True,
            )
            (a.folder / f"{posture}-{ms}.json").write_text(
                json.dumps(
                    result,
                    allow_nan=False,
                    default=lambda n: n.item(),
                    ensure_ascii=False,
                )
                + "\n"
            )
