"""Unloaded 438-channel native branch/restart diagnostic. No training labels."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_session import Session
from impulse_audit import momentum
from native_report import save
from trc_ranges import violations


def vertical(m, obs):
    z = mj.MjData(m)
    z.qpos[:] = obs["qpos"]
    z.qvel[:] = obs["qvel"]
    mj.mj_kinematics(m, z)
    mj.mj_comPos(m, z)
    mj.mj_comVel(m, z)
    return momentum(m, z)[0][2]


def same(a, b):
    for key in ("qpos", "qvel", "activation"):
        np.testing.assert_array_equal(a[key], b[key])


class Interior(Session):
    """One-time contrast, never a runtime joint override or training reset."""

    def initial_pose(self, folder):
        original = super().initial_pose(folder)

        def pose(body, ex):
            q = original(body, ex)
            for side in "lr":
                for finger in range(2, 6):
                    for prefix in ("mcp", "pm", "md"):
                        name = f"{prefix}{finger}_flexion_{side}"
                        lo, hi = ex.m.joint(name).range
                        if q[name] != lo or not lo < hi:
                            raise ValueError("expected a boundary start")
                        q[name] = (lo + hi) / 2
            return q

        return pose


def run(folder, lib, ms, *, interior=False):
    cls = Interior if interior else Session
    s = cls(folder, lib, ms, 10, squat=True, fiber_start="static", include_levator=True)
    try:
        obs = s.reset()
        names = tuple(s.names)
        if len(names) != 438 or len(set(names)) != 438:
            raise ValueError("channels")
        ids = [names.index("vaslat_" + side) for side in "lr"]
        baseline = obs["activation"].copy()
        initial_axes = list(violations(s.live.boundary[1].model, obs["qpos"]))
        h0 = obs["qpos"][2]
        rows = []

        def advance(old, tick, case, action):
            _, d, _ = s.live.boundary
            m = d.model
            before = vertical(m, old)
            new, stop, end, info = s.step(action)
            if stop or end != (tick == 10) or tuple(s.names) != names:
                raise RuntimeError((case, tick, info.get("invalid_reason")))
            if set(new) != {"qpos", "qvel", "activation"}:
                raise ValueError("observation")
            seq = info["poststep_qpos"]
            n = int(10 / ms)
            if info["substep"] != n * tick or [k for k, _ in seq] != list(
                range((tick - 1) * n + 1, tick * n + 1)
            ):
                raise ValueError("clock")
            np.testing.assert_array_equal(seq[-1][1], new["qpos"])
            # Domain monitor in Session checks lumbar axes. Inspect all limited
            # axes separately for every captured post-step, including stop contact.
            bad = {}
            for k, q in seq:
                for name, value, lo, hi in violations(m, np.asarray(q)):
                    bad.setdefault(name, k)
            pair = {r["side"]: r for r in info["support"]}
            if set(pair) != {"l", "r"} or len(info["support"]) != 2:
                raise ValueError("feet")
            for row in pair.values():
                if row["n"] != n or row["tick"] != tick:
                    raise ValueError("window")
                np.testing.assert_allclose(
                    row["avg_N"] * 0.01, row["impulse_Ns"], rtol=0, atol=1e-10
                )
            imp = sum(r["impulse_Ns"] for r in pair.values())
            delta = vertical(m, new) - before
            weight = -m.body_subtreemass[1] * m.opt.gravity[2]
            rec = {
                "step_ms": ms,
                "case": case,
                "tick": tick,
                "end_ms": 10 * tick,
                "left_N": pair["l"]["avg_N"],
                "right_N": pair["r"]["avg_N"],
                "weight_N": weight,
                "floor_Ns": imp,
                "dp_z_Ns": delta,
                "defect_Ns": delta - imp + 0.01 * weight,
                "min_rear_N": min(r["min_rear_N"] for r in pair.values()),
                "slip_mm": max(r["max_move_mm"] for r in pair.values()),
                "floor_mm": max(r["floor_peak_mm"] for r in pair.values()),
                "pelvis_mm": 1000 * (new["qpos"][2] - h0),
                "lumbar_margin_rad": info["diagnostic"]["lumbar_margin_rad"],
                "lumbar_error_rad": info["diagnostic"]["lumbar_coupling_rad"],
                "truncated": int(end),
            }
            for side, i in zip("lr", ids, strict=True):
                j = m.joint("knee_angle_" + side)
                rec["excitation_" + side] = action[i]
                rec["activation_" + side] = new["activation"][i]
                rec["knee_deg_" + side] = np.degrees(new["qpos"][j.qposadr[0]])
                # Last solved substep, before integration. No coupled projection.
                rec["direct_Nm_" + side] = d.qfrc_applied[j.dofadr[0]]
            if not np.isfinite([v for k, v in rec.items() if k != "case"]).all():
                raise ValueError("nonfinite")
            rec.update(
                first_outside_step=min(bad.values(), default=None),
                outside_axes=" ".join(sorted(bad)),
            )
            return new, rec, info

        start, rec, _ = advance(obs, 1, "start", baseline)
        rec["reset_axes"] = " ".join(r[0] for r in initial_axes)
        rows.append(rec)
        checkpoint = json.loads(json.dumps(s.checkpoint(), allow_nan=False))
        control = []
        for case in ("fixed", "replay", "pulse"):
            obs = start if case == "fixed" else s.reset(snapshot=checkpoint)
            same(obs, start)
            for t in range(2, 11):
                u = baseline.copy()
                if case == "pulse" and t == 2:
                    u[ids] = 1
                obs, rec, info = advance(obs, t, case, u)
                if case == "fixed":
                    control.append((obs, rec, info))
                elif case == "replay":
                    prev, ref, log = control[t - 2]
                    same(prev, obs)
                    if ref != dict(rec, case="fixed") or log != info:
                        raise ValueError("branch mismatch")
                    continue
                elif t == 2:
                    diff = np.flatnonzero(
                        obs["activation"] != control[0][0]["activation"]
                    )
                    if set(diff) != set(ids):
                        raise ValueError("unexpected pulse response")
                rows.append(dict(rec, reset_axes=""))
            try:
                s.step(baseline)
            except RuntimeError:
                pass
            else:
                raise ValueError("step after truncation")
        return rows
    finally:
        s.close()


if __name__ == "__main__":
    folder, lib, dest, step, variant = sys.argv[1:]
    if variant not in ("original", "interior"):
        raise ValueError("reset")
    rows = run(Path(folder), lib, float(step), interior=variant == "interior")
    save(Path(dest), variant + "_" + step, rows)
