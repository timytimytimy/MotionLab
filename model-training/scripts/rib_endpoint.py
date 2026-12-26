"""Reconstruct COM drift and torso speed from stored 100 Hz observations only."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from squat_env import SquatEnv


def inspect(folder):
    e = SquatEnv(posture="girdle")
    results = {}
    try:
        e.reset(seed=7)
        m, d = e.m, e.fk
        for label in ("0.5-native", "0.25-native", "0.5-elastic", "0.25-elastic"):
            with np.load(folder / ("feedback-" + label + ".npz")) as z:
                xx = z["obs"]
            rows = []
            if xx.shape != (151, 1154):
                raise ValueError("expected full trace")
            for i, x in enumerate(xx):
                if i and i < 145:
                    continue
                d.qpos[:] = x[: m.nq]
                d.qvel[:] = x[m.nq : m.nq + m.nv]
                mj.mj_forward(m, d)
                foot = np.mean(
                    [d.body(n + "_" + s).xpos for s in "rl" for n in ("calcn", "toes")],
                    axis=0,
                )
                v = np.empty(6)
                mj.mj_objectVelocity(
                    m, d, mj.mjtObj.mjOBJ_BODY, m.body("torso").id, v, 0
                )
                rows.append(
                    {
                        "ms": i * 10,
                        "drift_m": float(
                            np.linalg.norm(d.subtree_com[1][:2] - foot[:2])
                        ),
                        "torso_rad_s": float(np.linalg.norm(v[:3])),
                    }
                )
            results[label] = rows
    finally:
        e.close()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(inspect(a.folder), allow_nan=False, indent=2) + "\n")
