"""Native MuJoCo Warp timing and mismatch check. Never supplies PPO rollouts."""

import argparse
import copy
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
from dip_policy import Dip


def snapshot(folder):
    """Capture the actual applied muscle loads entering the first reduced step."""
    with np.load(folder / "decoder.npz") as z:
        env = Dip(dict(z))
    with np.load(folder / "r00-0.npz") as z:
        action = z["actions"][0]
    captured = []
    try:
        env.reset(seed=7)
        knee = env.body.session.live.knee
        step = knee.step

        def record(m, d):
            if captured:
                return step(m, d)
            before = copy.copy(d)
            result = step(m, d)
            captured.append((m, before, d.qvel.copy()))
            return result

        knee.step = record
        env.step(action.clip(-1, 1))
        return captured[0]
    finally:
        env.close()


def run(folder, sizes):
    import mujoco_warp as mw
    import warp as wp

    wp.init()
    m, d, target = snapshot(folder)
    mj.mj_forward(m, d)
    model = mw.put_model(m)
    native = copy.copy(d)
    mj.mj_step(m, native)
    for n in sizes:

        def reset(n=n):
            return mw.put_data(m, d, nworld=n, nconmax=64, njmax=256)

        w = reset()
        mw.step(model, w)
        wp.synchronize()
        v = w.qvel.numpy()
        row = {
            "worlds": n,
            "cpu_contacts": native.ncon,
            "gpu_contacts": int(w.nacon.numpy()[0]),
            "cpu_nefc": native.nefc,
            "gpu_nefc_range": [int(w.nefc.numpy().min()), int(w.nefc.numpy().max())],
            "cpu_native_vs_task": float(abs(native.qvel - target).max()),
            "gpu_vs_task": float(abs(v - target).max()),
            "gpu_vs_native": float(abs(v - native.qvel).max()),
            "force_norm": float(np.linalg.norm(d.qfrc_applied)),
        }
        w = reset()
        with wp.ScopedCapture() as c:
            mw.step(model, w)
        wp.synchronize()
        start = time.perf_counter()
        for _ in range(20):
            wp.capture_launch(c.graph)
        wp.synchronize()
        row.update(
            native_substeps_s=20 * n / (time.perf_counter() - start),
            finite=bool(
                np.isfinite(w.qpos.numpy()).all() and np.isfinite(w.qvel.numpy()).all()
            ),
        )
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--sizes", type=int, nargs="+", choices=[256, 1024], default=[1024, 256]
    )
    args = p.parse_args()
    run(args.folder, args.sizes)
