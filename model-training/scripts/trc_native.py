"""Start a gravity-loaded native simulation at an optical bottom, with no tracking."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_start import Joint
from lumbar_image import install_image
from native_contact import native
from native_report import save
from trc_balance import balanced, foot_loads
from trc_ranges import violations


class Load:
    def __init__(self):
        self.samples = []

    def load_start(self, m, d):
        self.start = balanced(m, d)
        scratch = mj.MjData(m)
        scratch.qpos[:] = d.qpos
        mj.mj_inverse(m, scratch)
        self.normal = []
        self.contact = []
        floor = m.geom("floor").id
        for i, c in enumerate(scratch.contact):
            if floor not in c.geom or c.efc_address < 0:
                continue
            force = np.zeros(6)
            mj.mj_contactForce(m, scratch, i, force)
            if np.linalg.norm(force[1:]) > 1e-7:
                raise ValueError("non-normal")
            self.normal.append(force[0])
            self.contact.append(tuple(c.geom))

    def support(self, d, P, G, x, gravity, passive):
        m = d.model
        floor = m.geom("floor").id
        if [tuple(c.geom) for c in d.contact if floor in c.geom] != self.contact:
            raise ValueError("contact mismatch")
        self.target = gravity - passive - G @ self.normal
        np.testing.assert_allclose(self.target[:6], 0, atol=1e-5)

    def __call__(self, *args):
        pass

    def reallocate(self, target):
        return self.target[6:]

    def observe(self, m, d, t):
        self.samples.append(foot_loads(m, d))


def probe(folder, lib, path, frame, ms, *, audit=None):
    with np.load(path, allow_pickle=False) as raw:
        (j,) = np.flatnonzero(raw["frames"] == frame)
        q = raw["qpos"][j]
        if raw["allow_training"]:
            raise ValueError("diagnostic input")
    if audit is None:
        audit = Load()
    drive = Joint(folder)
    drive.include_levator = True
    drive.audit = audit

    def initial(b, ex):
        m = ex.m
        install_image(m, folder)
        bad = list(violations(m, q))
        if bad:
            raise ValueError(("outside optical pose", bad))
        b.root[:] = q[:7]
        b.fiber_start = "static"
        b.support_audit = audit.support
        audit.routes = b.routes
        pose = {n: q[m.joint(n).qposadr[0]] for n in ex.names if n not in ex.curves}
        d = mj.MjData(m)
        d.qpos[:7] = q[:7]
        ex.forward(d, pose)
        np.testing.assert_allclose(d.qpos, q, atol=1e-9, rtol=0)
        audit.weight = -m.body_mass.sum() * m.opt.gravity[2]
        return pose

    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        100,
        drive,
        observer=audit.observe,
        joint_start=True,
        initial_pose=initial,
        preserve_chart=True,
    )
    trace = np.array(result["trace"])
    if trace[-1, 0] != 100 or drive.summary[-1]["count"] != 438:
        raise ValueError("incomplete")
    forces = np.array(audit.samples)
    feet = forces.sum(axis=2)
    worst = max(
        (r for r in drive.axes if r["count"] == 438),
        key=lambda r: abs(r["residual_Nm"]),
    )
    return dict(
        frame=frame,
        ms=ms,
        **audit.start,
        weight_N=audit.weight,
        min_rear_N=forces[:, :, 0].min(),
        mean_vertical_N=feet.sum(axis=1).mean(),
        min_left_N=feet[:, 0].min(),
        min_right_N=feet[:, 1].min(),
        end_root_mm=trace[-1, 1],
        max_floor_mm=-trace[:, 2].min(),
        max_curve_deg=trace[:, 3].max(),
        max_curve_mm=trace[:, 4].max(),
        bound_Nm=drive.summary[-1]["lower_bound"],
        replay_Nm=drive.replay,
        worst_axis=worst["name"],
        worst_Nm=worst["residual_Nm"],
    )


if __name__ == "__main__":
    folder, lib, src, dest, ms, count = sys.argv[1:]
    rows = []
    for i, frame in enumerate([240, 654, 1080, 1496, 1911][: int(count)], 1):
        try:
            row = probe(
                Path(folder), lib, Path(src) / f"dev01_{i}.npz", frame, float(ms)
            )
        except ValueError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][0] != "not balanced":
                raise
            print(frame, exc, flush=True)
            row = {
                "frame": frame,
                "ms": float(ms),
                "status": "unbalanced",
                "best_abs_residual": min(r[0] for r in exc.args[0][1]),
            }
        else:
            row["status"] = "diagnostic_only" if row["min_rear_N"] > 0 else "lost_rear"
        print(row, flush=True)
        rows.append(row)
    keys = dict.fromkeys(k for r in rows for k in r)
    save(Path(dest), "bottom_" + ms, [{k: r.get(k, "") for k in keys} for r in rows])
