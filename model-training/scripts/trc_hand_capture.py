"""Private MuJoCo snapshots. Store only in a throwaway directory outside Git."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from trc_fixture import build, surface
from trc_loaded_session import Loaded


def capture(r, folder, output):
    p = Loaded(r, folder / "private_20")
    u = p.reset(654, 25)[-428:].copy()
    q = [r.d.qpos.copy()]
    for _ in range(25):
        _, stop, end, info = p.step(u)
        # The endpoint may be in a partial window if the source domain was left.
        for i, x in (*p.clock.completed_poses, *p.clock.pending_poses):
            if i < len(q):
                continue
            if i != len(q):
                raise ValueError("missing sample")
            q.append(np.asarray(x))
        if stop or end:
            break
    if len(q) != len(r.equipment.history) + 1 or not np.array_equal(q[-1], r.d.qpos):
        raise ValueError("capture length")
    with output.open("xb") as fp:
        np.savez_compressed(
            fp,
            q=np.array(q),
            bar_mm=[0] + [z["bar_mm"] for z in r.equipment.history],
            reason=info["reason"],
            allow_training=False,
        )


if __name__ == "__main__":
    folder, lib, source, base, new, out = map(Path, sys.argv[1:7])
    out.mkdir(exist_ok=False)
    r = build(folder, lib, source, 20)
    surface(r)
    mj.mj_saveModel(r.m, str(out / "view.mjb"), None)
    orig = r.m.eq_data.copy()
    capture(r, base, out / "old.npz")
    r.m.eq_data[:] = orig
    capture(r, new, out / "new.npz")
