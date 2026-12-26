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


def replay_commands(path, horizon, mapping, ms):
    """Replay the same raw actions, even when the original policy was rejected."""
    with np.load(path) as rec:
        posture = rec["posture"].item()
        actions = rec["commands"][:, 0]
    env = SquatEnv(posture=posture, horizon=horizon, action_map=mapping, ms=ms)
    try:
        env.reset(seed=7)
        for i, command in enumerate(actions):
            _, _, done, limit, info = env.step(command)
            if not i:
                change = np.linalg.norm(env.last - env.bias)
            if done or limit:
                break
        return {
            "windows": i + 1,
            "ms": env.session.clock.steps * ms,
            "first_excitation_change_L2": float(change),
            "reason": info["reason"],
            "knee_r_deg": float(np.degrees(env.fk.joint("knee_angle_r").qpos[0])),
        }
    finally:
        env.close()


def compare(folder):
    """Same 1.5 s attempts, direct excitation, replay every command through failure."""
    from squat_ppo import episode, replay
    from stand_balance import Stretch

    folder.mkdir(parents=True, exist_ok=False)
    report = {"comparison": "stretch"}
    for ms in (0.5, 0.25):
        for pose in ("source", "girdle"):
            e = SquatEnv(posture=pose, ms=ms)
            try:
                e.reset(seed=7)
                cases = (
                    [("source", "hold")]
                    if pose == "source"
                    else [("girdle", "hold"), ("feedback", Stretch(e))]
                )
                for name, policy in cases:
                    key = name if ms == 0.5 else name + "_half"
                    path = folder / (key + ".npz")
                    result = episode(e, policy, path)
                    replay(e, path)
                    with np.load(path) as data:
                        support, slip, err = data["valid_support_slip_impulse"].T
                        result.update(
                            ms=ms,
                            replay=True,
                            minimum_support_N=float(min(support)),
                            peak_slip_mm=float(1000 * max(slip)),
                            peak_impulse_error_Ns=float(max(abs(err))),
                            stop_ms=ms * result["last_substep"],
                        )
                    print(key, result, flush=True)
                    report[key] = result
            finally:
                e.close()
    (folder / "result.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, nargs="+", default=[0.5, 0.25])
    p.add_argument("--poses", nargs="+", default=["source", "girdle", "girdle_thumb"])
    p.add_argument(
        "--compare", action="store_true", help="paired control and replay at both steps"
    )
    a = p.parse_args()
    if a.compare:
        compare(a.folder)
        raise SystemExit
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
