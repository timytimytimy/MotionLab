"""Persist generalized coordinates for rendering and verify wrap branches on accepted steps."""

import json
import sys
from pathlib import Path

import numpy as np
from body_rollout import Body
from body_variant import AC, SC
from joint_transfer import endpoints


def capture(body, mode, push, ms, dest):
    observe, gaps = endpoints(body.m)
    frames = []
    counts = []
    scap = []
    ids = [body.m.actuator("IL_L2_" + s).trnid[0] for s in "rl"]

    def record(m, d, t, normal):
        observe(d)
        counts.append(d.ten_wrapnum[ids].copy())
        if t % 10 == 0:
            frames.append(d.qpos.copy())
            if body.free:
                scap.append(
                    [d.joint(n + "_" + s).qpos[0] for s in "rl" for n in SC + AC]
                )

    r = body.run(ms, True, push, 2000, record, mode)
    row = dict(
        **r,
        inside=gaps(),
        il_switches=np.count_nonzero(np.diff(counts, axis=0), axis=0).tolist(),
    )
    if scap:
        axes = [n + "_" + s for s in "rl" for n in SC + AC]
        row["shoulders"] = {
            n: [
                float(min(v)),
                float(max(v)),
                float(v[-1]),
                float(body.ex.source_ranges[n][0]),
                float(body.ex.source_ranges[n][1]),
            ]
            for n, v in zip(axes, np.array(scap).T)
        }
    np.savez_compressed(dest, qpos=np.array(frames))
    return row


if __name__ == "__main__":
    body = Body(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "free")
    mode = sys.argv[4]
    print(
        json.dumps(
            capture(body, mode, True, float(sys.argv[5]), sys.argv[6]), allow_nan=False
        )
    )
