"""Preserve original shoulder pose on release and check independent motion."""

import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC
from exact_joints import Exact
from joint_source import host
from native_contact import wrist
from native_report import save
from native_shoulder import Extra


def validate(folder):
    old = Exact(folder)
    new = Exact(folder, free_shoulders="chart")
    d0, d = [mj.MjData(ex.m) for ex in [old, new]]
    for deg in (0, 5, 15, 30, 45, 60, 90, 120, 150):
        q = {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"}
        old.forward(d0, q)
        for side in "rl":
            for key in SC + AC:
                n = key + "_" + side
                q[n] = d0.joint(n).qpos[0]
        B = new.forward(d, q)
        for side in "rl":
            cols = [new.names.index(k + "_" + side) for k in SC + AC + GH]
            error = []
            block = []
            for body in ("clavicle", "scapula", "humerus", "ulna", "capitate"):
                n = body + "_" + side
                x, R = host(d0, n)
                y, S = host(d, n)
                error.append((np.linalg.norm(x - y), np.linalg.norm(R - S)))
                J = np.zeros((3, new.m.nv))
                mj.mj_jacBody(new.m, d, None, J, new.m.body(n).id)
                block.append(J @ B[:, cols])
            matrix = np.vstack(block[:3])
            yield dict(
                deg=deg,
                side=side,
                pos_m=max(x[0] for x in error),
                rot_error=max(x[1] for x in error),
                rank=np.linalg.matrix_rank(matrix, tol=1e-8),
                min_sigma=np.linalg.svd(matrix, compute_uv=False)[-1],
            )


def dynamics(folder, root):
    extra = Extra(folder)

    def add(spec):
        wrist(spec)
        extra.add(spec)

    m = Exact(folder, free_shoulders="chart", probe_hook=add).m
    idx = [
        i
        for i, j in enumerate(m.eq_obj1id)
        if m.joint(j).name.startswith(("unrotscap_", "unrothum_"))
    ]
    assert len(idx) == 10
    for mode in ("joint", "reserve", "economy"):
        for step in ("1", "0.25"):
            a = json.loads((root / ("src" + mode + "." + step)).read_text())
            x = np.array(a["qpos"]) - m.qpos0
            assert len(x) == 501
            slave = x[:, m.jnt_qposadr[m.eq_obj1id[idx]]]
            master = x[:, m.jnt_qposadr[m.eq_obj2id[idx]]]
            gap = slave - (master[:, :, None] ** np.arange(5) * m.eq_data[idx, :5]).sum(
                2
            )
            yield dict(
                mode=mode,
                ms=step,
                replay_Nm=a["replay"],
                max_virtual_error_deg=np.degrees(abs(gap).max()),
                limit_Nms=sum(a["limits"].values()),
                end_height_change_mm=a["trace"][-1][1],
            )


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    save(Path(sys.argv[3]), "rank", list(validate(folder)))
    save(Path(sys.argv[3]), "chart", list(dynamics(folder, Path(sys.argv[2]))))
