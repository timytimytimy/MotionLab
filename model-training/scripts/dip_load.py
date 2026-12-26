"""Replay applied muscle forces on the right leg. No change to state or control."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
from body_rollout import arms
from rib_backward import BackwardTrial, DiscreteTrial


def run(folder, ms, discrete=False, balance=False, intent=False):
    if intent:
        discrete = balance = True
    variant = DiscreteTrial if discrete else BackwardTrial
    key = f"{ms}-discrete" if discrete else str(ms)
    if balance:
        key = "damped_motion-" + key
    if intent:
        key = f"intent-{ms}"
    source = key if intent else "dip-" + key
    e = variant(posture="girdle", task="dip", ms=ms, horizon=150)
    try:
        with np.load(folder / f"{source}.npz") as file:
            saved = file["obs"]
            commands = file["commands"]
        o, _ = e.reset(seed=7)
        np.testing.assert_array_equal(o, saved[0])
        m, d = e.m, e.fk
        b = e.session.cache["reset"][0]
        k = e.session.live.knee
        velocity_ids = [
            m.joint(n + "_r").dofadr[0]
            for n in ("hip_flexion", "knee_angle", "ankle_angle")
        ]
        ci = [k.ids[j] for j in velocity_ids]
        iv = e.session.names.index("vaslat_r")
        if b.case.names[iv] != "vaslat_r":
            raise ValueError("channel")
        f0 = b.case.step
        s0 = k.step
        muscles = []
        if intent:
            from dip_balance import Monitor

            monitor = Monitor(e)
            s0 = monitor.after
            for name, j in (("glmax2_r", 0), ("semimem_r", 1), ("soleus_r", 2)):
                ix = e.session.names.index(name)
                if b.case.names[ix] != name:
                    raise ValueError("channel")
                muscles.append((name, ix, j))
        lower = []
        tension = None
        q = []

        def force(*a, **kw):
            nonlocal tension
            state, f, extra = f0(*a, **kw)
            tension = f.copy()
            return state, f, extra

        def measure(model, data):
            R = arms(model, data, np.eye(model.nv))[b.ids]
            s0(model, data)
            B = k.P[:, ci]
            tau = (R @ B) * tension[:, None]
            err = max(abs(tau.sum(0) - B.T @ data.qfrc_applied))
            if not np.isfinite(err) or err > 1e-7:
                raise ValueError("moment")
            if intent:
                lower.append(
                    [z for _, ix, j in muscles for z in (tension[ix], tau[ix, j])]
                )
            q.append([*tau.sum(0), tension[iv], tau[iv, 1], err])

        info = []
        xyz = []

        def sample():
            mj.mj_forward(m, d)
            xyz.append(d.xpos.copy())
            feet = np.mean(
                [d.body(n + "_" + s).xpos for n in ("calcn", "toes") for s in "rl"],
                axis=0,
            )
            v = np.empty(6)
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, m.body("torso").id, v, 0)
            return [*(1000 * (d.subtree_com[1] - feet)[:2]), np.linalg.norm(v[:3])]

        initial = sample()
        with patch.object(k, "step", measure), patch.object(b.case, "step", force):
            for i, cmd in enumerate(commands, 1):
                q.clear()
                lower.clear()
                if intent:
                    monitor.rows.clear()
                o, _, stop, trunc, r = e.step(cmd)
                np.testing.assert_array_equal(o, saved[i])
                if len(q) != round(10 / ms) or not r["valid_transition"]:
                    raise ValueError("step")
                values = sample()
                info.append(
                    [
                        i * 10,
                        *np.mean(q, axis=0)[:5],
                        o[271 + iv],
                        *values,
                        max(row[-1] for row in q),
                        *(
                            [
                                z
                                for a, (_, ix, _) in enumerate(muscles)
                                for z in (
                                    *np.mean(lower, axis=0)[2 * a : 2 * a + 2],
                                    o[271 + ix],
                                )
                            ]
                            if intent
                            else []
                        ),
                        *(
                            [
                                sum(row[j] <= 1e-9 for row in monitor.rows)
                                for j in (8, 9)
                            ]
                            if intent
                            else []
                        ),
                    ]
                )
                if stop or trunc:
                    break
        if balance:
            ref = json.loads((folder / f"{source}.json").read_text())
            if (
                len(info) != len(commands)
                or len(info) != ref["valid"]
                or not (stop or trunc)
                or r["success"] != ref["success"]
                or e.lock != ref["lock"]
            ):
                raise ValueError("balance replay")
            np.testing.assert_allclose(
                np.array(info)[:, [1, 3]],
                np.array(ref["trace"])[:, [16, 14]],
                rtol=0,
                atol=1e-7,
            )
            if discrete and e.surface.peak != ref["peak_positive_side_J"]:
                raise ValueError("peak work")
        elif len(info) != 150:
            raise ValueError("short")
        np.savez_compressed(
            folder / f"body-{key}.npz",
            xyz=xyz,
            parents=m.body_parentid,
            names=[m.body(i).name for i in range(m.nbody)],
        )
        result = {
            "ms": ms,
            "initial": initial,
            "columns": [
                "ms",
                "hip_Nm",
                "knee_Nm",
                "ankle_Nm",
                "vaslat_N",
                "vaslat_Nm",
                "activation",
                "dx_mm",
                "dy_mm",
                "torso_rad_s",
                "residual",
                *[
                    name + "_" + suffix
                    for name, _, _ in muscles
                    for suffix in ("N", "Nm", "activation")
                ],
                *(["front_zero_r_steps", "front_zero_l_steps"] if intent else []),
            ],
            "trace": np.round(info, 10).tolist(),
        }
        print(initial, info[58], info[-1], flush=True)
        (folder / f"load-{key}.json").write_text(
            json.dumps(result, allow_nan=False) + "\n"
        )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, default=0.5)
    p.add_argument("--discrete", action="store_true")
    p.add_argument("--balance", action="store_true")
    p.add_argument("--intent", action="store_true")
    a = p.parse_args()
    run(a.folder, a.ms, a.discrete, a.balance, a.intent)
