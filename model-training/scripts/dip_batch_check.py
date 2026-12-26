"""Compare the composed step against native uninterrupted action replay."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from dip_backend import make_env
from dip_batch import Batch
from dip_batch_task import Support


def run(a):
    torch.set_num_threads(1)
    env = make_env(a.folder / "decoder.npz", backend="cpu")
    env.reset(seed=7)
    b = Batch(env, a.worlds, a.geometry, a.muscle, a.device, support_factory=Support)
    live = env.body.session.live
    old = live.knee.step
    records = []

    def record(m, d):
        u = live.u.copy()
        old(m, d)
        records.append((u, d.qpos.copy(), d.qvel.copy(), live.knee.last.copy()))

    live.knee.step = record
    with np.load(a.folder / "r00-0.npz") as z:
        for action in z["actions"][: a.steps]:
            if any(env.step(action.clip(-1, 1))[2:4]):
                break
    cmds, q, v, acc = [b.put(np.array(t)) for t in zip(*records, strict=True)]
    u = cmds[:, None, :].expand(-1, a.worlds, -1)
    b.tick(u[0].contiguous())
    print(
        "first",
        *(
            float((t - s[0]).abs().max())
            for t, s in zip([b.q, b.v, b.warm], [q, v, acc], strict=True)
        ),
        b.errors[0].tolist(),
        flush=True,
    )
    b.reset()
    if a.graph:
        b.capture(u[0].contiguous(), a.corrections)
    start = time.monotonic()
    for i, cmd in enumerate(u):
        if a.graph:
            b.replay(cmd)
        else:
            b.tick(cmd.contiguous(), a.corrections, a.refinements)
        if (i + 1) % 20 == 0:
            errors = b.errors.amax(0).tolist()
            elapsed = time.monotonic() - start
            print(
                json.dumps(
                    {
                        "retries": getattr(b, "retry_count", 0),
                        "ticks": i + 1,
                        "worlds": b.n,
                        "seconds": elapsed,
                        "fps": (i + 1) * b.n / 20 / elapsed,
                        "q": float((b.q - q[i]).abs().max()),
                        "v": float((b.v - v[i]).abs().max()),
                        "errors": errors,
                    }
                ),
                flush=True,
            )
            if (
                not np.all(np.array(errors) < [1, 1e-6, 1e-6, 1e-12, 1e-10, 1e-6])
                or not (b.q - q[i]).abs().max() < 1e-6
                or not (b.v - v[i]).abs().max() < 1e-5
            ):
                raise ValueError("parity")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("geometry", type=Path)
    p.add_argument("--muscle", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--worlds", type=int, default=1)
    p.add_argument("--corrections", type=int, default=4)
    p.add_argument("--refinements", type=int, default=12)
    run(p.parse_args())
