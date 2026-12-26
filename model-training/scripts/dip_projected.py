"""Check a batch of projected substeps against a native squat with moving geometry."""

import argparse
from pathlib import Path

import numpy as np
from dip_dynamics import HEIGHT, WIDTH, N, direct, pack, supported_contacts
from dip_policy import Dip


def capture(folder):
    with np.load(folder / "decoder.npz") as z:
        env = Dip(dict(z))
    with np.load(folder / "r00-0.npz") as z:
        actions = z["actions"]
    try:
        env.reset(seed=7)
        knee = env.body.session.live.knee
        m = env.body.m
        original = knee.step
        n = 1024
        ix = np.linspace(0, 20 * len(actions) - 1, n, dtype=int)
        frames = np.zeros((n, HEIGHT, WIDTH))
        damping = np.empty((n, N, N))
        velocity = np.empty((n, N))
        target = np.empty_like(velocity)
        acceleration = np.empty_like(velocity)
        index = 0
        tick = 0

        def solve(*args):
            if index < n and tick == ix[index]:
                d = args[4]
                if not (supported_contacts(d) and pack(frames[index], *args)):
                    raise ValueError(
                        (tick, np.unique(d.efc_type, return_counts=True), d.contact.mu)
                    )
                velocity[index] = d.qvel[knee.keep]
                damping[index] = knee.P.T @ (m.dof_damping[:, None] * knee.P)
            return direct(*args)

        def record(model, d):
            nonlocal index, tick
            original(model, d)
            if index < n and tick == ix[index]:
                acceleration[index] = knee.last
                target[index] = d.qvel[knee.keep]
                index += 1
            tick += 1

        knee.acceleration_solver = solve
        knee.step = record
        for action in actions:
            _, _, end, cut, info = env.step(action.clip(-1, 1))
            if end or cut:
                break
        if index != n or not info["success"]:
            raise ValueError((info, index))
        return {
            "frames": frames,
            "damping": damping,
            "velocity": velocity,
            "target": target,
            "acceleration": acceleration,
            "h": m.opt.timestep,
        }
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    if not args.cache.exists():
        np.savez(args.cache, **capture(args.folder))
    import json
    import time

    import torch
    from dip_dynamics import projected_step

    torch.set_num_threads(1)
    with np.load(args.cache) as data:
        frames, damping, velocity = [
            torch.tensor(data[k], device="cuda")
            for k in ("frames", "damping", "velocity")
        ]
        h = float(data["h"])
        for it in (0, 2, 4, 6):
            start = time.perf_counter()
            for rep in range(12):
                a, v, r, status = projected_step(frames, damping, velocity, h, it)
                if rep == 1:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
            torch.cuda.synchronize()
            dt = time.perf_counter() - start
            print(
                json.dumps(
                    {
                        "iterations": it,
                        "substeps_s": len(frames) * 10 / dt,
                        "failed": int(status.count_nonzero()),
                        "accepted": int((r.abs().amax(1) < 1e-9).sum()),
                        "max_residual": float(r.abs().max()),
                        "max_da": float(
                            abs(a.cpu().numpy() - data["acceleration"]).max()
                        ),
                        "max_dv": float(abs(v.cpu().numpy() - data["target"]).max()),
                    }
                ),
                flush=True,
            )

            if it >= 4 and (status.any() or not (r.abs().amax(1) < 1e-9).all()):
                raise RuntimeError("projection residual")
            if it >= 4:
                np.testing.assert_allclose(
                    v.cpu().numpy(), data["target"], atol=1e-10, rtol=0
                )
                np.testing.assert_allclose(
                    a.cpu().numpy(), data["acceleration"], atol=1e-7, rtol=1e-9
                )
