"""Check actual MuJoCo limit rows at identical replay states, without integrating."""

import copy
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from lumbar_image import install_image
from native_report import save


def replay(folder, private):
    from d0_chart import Source

    a = Source(folder).m
    b = copy.copy(a)
    old = a.jnt_range.copy()
    bounds = install_image(b, folder)
    np.testing.assert_array_equal(a.jnt_range, old)
    np.testing.assert_array_equal(a.jnt_limited, b.jnt_limited)
    ds = [mj.MjData(m) for m in (a, b)]
    for i in range(1, 6):
        with np.load(private / f"dev01_{i}.npz", allow_pickle=False) as raw:
            for frame, q in zip(raw["frames"], raw["qpos"], strict=True):
                flags = []
                for m, d in zip((a, b), ds, strict=True):
                    mj.mj_resetData(m, d)
                    d.qpos[:] = q
                    mj.mj_forward(m, d)
                    flags.append(
                        {
                            m.joint(k).name
                            for k in d.efc_id[
                                d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
                            ]
                        }
                    )
                np.testing.assert_array_equal(ds[0].xpos, ds[1].xpos)
                np.testing.assert_array_equal(ds[0].xmat, ds[1].xmat)
                if (flags[0] ^ flags[1]) - bounds.keys():
                    raise ValueError("nonlumbar")
                yield {
                    "rep": i,
                    "frame": int(frame),
                    "before": "|".join(sorted(flags[0] & bounds.keys())),
                    "after": "|".join(sorted(flags[1] & bounds.keys())),
                    "other": len(flags[1] - bounds.keys()),
                }


if __name__ == "__main__":
    folder, private, out = map(Path, sys.argv[1:])
    rows = list(replay(folder, private))
    if len(rows) != 982:
        raise ValueError("development grid")
    print(
        len(rows),
        sum(bool(r["before"]) for r in rows),
        sum(bool(r["after"]) for r in rows),
    )
    save(out, "stops", [r for r in rows if r["before"] or r["after"]])
