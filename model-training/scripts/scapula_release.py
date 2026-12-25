"""Start the free candidate at matched right-arm landmarks then release for 100 ms."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC
from joint_start import Joint, solve
from native_contact import native
from native_report import save
from scipy.spatial.transform import Rotation
from shoulder_seed import Transfer


def pose(d):
    m = d.model
    R = d.body("thorax").xmat.reshape(3, 3)
    v = R.T @ (
        d.xanchor[m.joint("elbow_flex_r").id] - d.xanchor[m.joint("shoulder_elv_r").id]
    )
    return (
        np.degrees(np.arctan2(np.hypot(v[0], v[2]), -v[1])),
        np.degrees(np.arctan2(v[0], v[2])),
        R.T @ d.body("scapula_r").xmat.reshape(3, 3),
    )


class Drive(Joint):
    include_levator = True

    def audit(self, A, lo, hi, target, names, axes, lengths):
        ix = [i for i, n in enumerate(axes) if n.endswith("_r") and "clavicular" in n]
        self.bound = solve(A[ix], lo, hi, target[ix])[3]


def run(folder, lib, source, deg, ms, *, diagnostic=False):
    with (source / "pose.csv").open() as f:
        (row,) = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "landmark" and int(r["target"]) == deg
        ]

    class Counterfactual(Drive):
        def add(self, spec):
            super().add(spec)
            spec.joint("acromioclavicular_r2_r").limited = mj.mjtLimited.mjLIMITED_FALSE

    driver = Counterfactual(folder) if diagnostic else Drive(folder)
    transfer = Transfer(folder, chart="source")
    samples = []
    limits = []
    names = [k + "_r" for k in SC + AC + GH]
    torques = []

    def setup(body, ex):
        body.fiber_start = "static"
        body.initial["shoulder_elv_r"] = np.radians(float(row["command_deg"]))
        body.initial["elv_angle_r"] = np.radians(float(row["command_plane_deg"]))
        return transfer(body, ex)

    def watch(ex, d, t):
        samples.append(pose(d))
        limits.append(
            [
                min(
                    d.joint(k + "_r").qpos[0] - d.model.joint(k + "_r").range[0],
                    d.model.joint(k + "_r").range[1] - d.joint(k + "_r").qpos[0],
                )
                for k in SC + AC + GH
            ]
        )

    def contact(m, d, t):
        limit = d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
        tau = np.bincount(
            d.efc_id[limit], weights=abs(d.efc_force[limit]), minlength=m.njnt
        )
        torques.append([tau[m.joint(k).id] for k in names])

    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        100,
        driver,
        joint_start=True,
        initial_pose=setup,
        preserve_chart=True,
        before_step=watch,
        observer=contact,
    )
    if len(samples) != round(100 / ms):
        raise ValueError("early stop")
    np.testing.assert_allclose(samples[0][:2], [deg, 0], atol=1e-5, rtol=0)
    limits = np.array(limits)
    for i in [round(t / ms) for t in (0, 10, 50, 90, 99)]:
        worst = names[limits[: i + 1].min(axis=0).argmin()]
        start = np.flatnonzero(limits[: i + 1].min(axis=1) < 0)
        forces = np.array(torques[: i + 1])
        a, p, R = samples[i]
        drift = np.degrees(Rotation.from_matrix(R @ samples[0][2].T).magnitude())
        yield {
            "target": deg,
            "ms": ms,
            "time_ms": i * ms,
            "elevation": a,
            "plane": p,
            "scapula_drift_deg": drift,
            "min_margin_deg": np.degrees(limits[: i + 1].min()),
            "worst": worst,
            "first_cross_ms": ms * start[0] if len(start) else "",
            "peak_limit_Nm": forces.max(),
            "limit_Nms": np.array(torques)[:i].sum() * ms * 0.001,
            "right_girdle_bound": driver.bound,
            "whole_bound": driver.summary[-1]["lower_bound"],
            "z_mm": result["trace"][i][1],
        }


if __name__ == "__main__":
    folder, lib, source, out, deg, ms = sys.argv[1:]
    save(
        Path(out),
        "release_" + deg + "_" + ms,
        list(run(Path(folder), lib, Path(source), int(deg), float(ms))),
    )
