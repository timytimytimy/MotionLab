"""Build physical resets from the recorded excitations of a prior small squat."""

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from dip_dynamics import direct
from rib_backward import DiscreteTrial
from squat_course_reward import Progress
from w0_native import Native


def configure(e):
    k = e.session.live.knee
    k.native_newton = True
    k.acceleration_solver = direct
    e.session.live.drive.base.vectorized = True


def build(root, out):
    out.mkdir(parents=True, exist_ok=False)
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.enable_contact()
    obs, _ = e.reset(seed=7)
    configure(e)
    with np.load(root / "whole/p0032-60-0-0.5.npz") as a:
        ref = a["obs"]
        np.testing.assert_array_equal(a["names"], e.session.names)
    np.testing.assert_allclose(obs[:271], ref[0, :271], atol=1e-6)
    contacts = SimpleNamespace(
        m=e.m,
        floor=e.m.geom("floor").id,
        feet=[e.m.body(n).id for n in ("calcn_r", "toes_r", "calcn_l", "toes_l")],
    )
    progress = Progress()
    try:
        for i, u in enumerate(ref[1:, 709:1147], 1):
            _, _, end, cut, info = e.step(u.astype(float) - e.bias)
            if not info["valid_transition"]:
                raise ValueError(info)
            depth = e.z0 - e.com[2]
            progress.reward(info, e.goal, depth, e.vcom[2], e.bottom)
            if i in (30, 40, 45, 50, 55, 60, 65, 70, 75):
                meta = {
                    "i": i,
                    "touch": Native.forces(
                        contacts, e.session.live.boundary[1]
                    ).tolist(),
                    "depth": float(depth),
                    "v": float(e.vcom[2]),
                    "bottom": bool(e.bottom),
                    "progress": asdict(progress),
                }
                print(json.dumps(meta), flush=True)
                (out / f"{i}.json").write_text(
                    json.dumps(dict(**meta, snapshot=e.checkpoint()))
                )
            if end or cut:
                break
    finally:
        e.close()


if __name__ == "__main__":
    import sys

    build(*map(Path, sys.argv[1:]))
