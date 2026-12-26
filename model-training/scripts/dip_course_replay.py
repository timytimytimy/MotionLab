"""Independent single-body validation of frozen course policies, no reference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from dip_backend import Simulation
from dip_course import HOLD
from dip_evaluate import TorsoPulse
from stable_baselines3 import PPO


def replay(decoder, checkpoint, depth, force, ms, output, hard_contact=False):
    torch.set_num_threads(1)
    model = PPO.load(checkpoint, device="cpu")
    with np.load(decoder) as d, np.load(checkpoint.parent / "interface.npz") as z:
        np.testing.assert_array_equal(d["basis"], z["basis"][:2])
        env = Simulation(
            {**dict(d), "basis": z["basis"]}, ms=ms, physics="newton", reward_mode="A"
        )
        w, b, scale = z["weight"], z["bias"], z["scale"]
    if hard_contact:
        env.body.enable_contact()
    obs, _ = env.reset(seed=7)
    body, h = env.body, env.h
    body.goal = depth * 0.001
    obs = env.features()
    body.session.live.knee.test_push = TorsoPulse(force, 310)
    rows = []
    states = [env.raw.copy()]
    states[0][-5] = body.goal
    commands = []
    excitation = []
    for t in range(body.horizon):
        if t % HOLD == 0:
            q = (body.fk.qpos[h.position] - env.prior["q0"]) / h.span
            v = body.fk.qvel[h.speed] * 0.1 / h.span
            x = np.r_[
                obs, np.clip(10 * q, -5, 5), np.clip(10 * v, -5, 5), body.goal / 0.04
            ].astype(np.float32)
            z = model.predict(x, deterministic=True)[0]
        a = z * scale
        a[[0, 1, -2, -1]] += w @ obs[:9] + b
        obs, _, end, cut, info = env.step(a.clip(-1, 1))
        if info["valid_transition"]:
            rows.append(
                [
                    1000 * env.drop,
                    1000 * env.dx,
                    info["slip_m"],
                    np.degrees(body.fk.joint("knee_angle_r").qpos[0]),
                    body.bottom,
                    body.lock,
                    info["support_N"],
                ]
            )
            excitation.append(body.last.copy())
            states.append(env.raw)
            commands.append(a.clip(-1, 1))
        if end or cut:
            break
    summary = {
        "checkpoint": checkpoint.stem,
        "ms": ms,
        "depth": depth,
        "force": force,
        "valid": len(rows),
        "peak": max([0] + [r[0] for r in rows]),
        "lock": max([0] + [r[5] for r in rows]),
        "reason": info["reason"],
    }
    output.mkdir(exist_ok=True, parents=True)
    tag = output / f"{checkpoint.stem}-{depth}-{force}-{ms}"
    np.savez(
        str(tag) + ".npz",
        obs=states,
        metrics=rows,
        actions=commands,
        excitation=excitation,
        hard_contact=hard_contact,
        reason=info["reason"],
        names=body.session.names,
        course=True,
    )
    Path(str(tag) + ".json").write_text(json.dumps(summary))
    env.close()
    print(json.dumps(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("decoder", "checkpoint", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--depth", type=int, default=40)
    p.add_argument("--force", type=int, default=0)
    p.add_argument("--ms", type=float, choices=[0.25, 0.5], default=0.5)
    p.add_argument("--hard-contact", action="store_true")
    replay(**vars(p.parse_args()))
