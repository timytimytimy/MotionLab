"""Replay a sampled pose with full-body allocation, no shoulder controller."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from free_blade import KEYS, err, host
from scapula_release import Drive, Rotation, Transfer, native, pose, save


def select(folder, deg):
    with (folder / f"blade_{deg}.csv").open() as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if r["accepted_ik"] == "1" and float(r["rib_mm"]) > 0
        ]
    return min(rows, key=lambda a: float(a["upper"]))


def run(folder, lib, source, data, deg, ms, *, radius=False, observe=None):
    selected = select(data, deg)
    with (source / "pose.csv").open() as f:
        (row,) = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "landmark" and int(r["target"]) == deg
        ]
    driver = Drive(folder)
    transfer = Transfer(folder, chart="source")
    samples = []
    torques = []
    check = {}

    def setup(body, ex):
        body.fiber_start = "static"
        if radius:
            from radius_routes import RadiusRoutes

            body.routes = RadiusRoutes(ex.m, folder / "mob7.osim")
        body.initial["shoulder_elv_r"] = np.radians(float(row["command_deg"]))
        body.initial["elv_angle_r"] = np.radians(float(row["command_plane_deg"]))
        q = transfer(body, ex)
        d = mj.MjData(ex.m)
        d.qpos[:7] = body.root
        ex.forward(d, q)
        start = host(d, "humerus_r")
        q.update({k: float(selected[k]) for k in KEYS})
        B = ex.forward(d, q)
        check["pose"] = max(abs(err(d, *start)))
        if check["pose"] > 1e-8:
            raise ValueError("reloaded pose")
        check["B"] = B[
            :, [ex.names.index(k) for k in KEYS + ["elbow_flex_r", "pro_sup_r"]]
        ]
        return q

    def before(ex, d, t):
        if observe is not None:
            observe(ex, d, t)
        if not samples:
            check["initial_Nm"] = np.linalg.norm(
                check["B"].T @ (d.qfrc_applied + d.qfrc_passive - d.qfrc_bias)
            )
        margin = min(
            min(
                d.joint(k).qpos[0] - ex.m.joint(k).range[0],
                ex.m.joint(k).range[1] - d.joint(k).qpos[0],
            )
            for k in KEYS
        )
        samples.append((*pose(d), margin))

    def after(m, d, t):
        ids = np.array([m.joint(k).id for k in KEYS])
        mask = (d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT) & np.isin(
            d.efc_id, ids
        )
        torques.append(abs(d.efc_force[mask]).sum())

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
        before_step=before,
        observer=after,
    )
    if len(samples) != round(100 / ms):
        raise ValueError("early stop")
    for t in (0, 10, 50, 90, 99):
        i = round(t / ms)
        a, p, R, _ = samples[i]
        yield {
            "deg": deg,
            "ms": ms,
            "sample": selected["sample"],
            "time_ms": t,
            "upper_limb_minimum": selected["upper"],
            "actual_initial_residual": check["initial_Nm"],
            "whole_bound": driver.summary[-1]["lower_bound"],
            "start_error": check["pose"],
            "elevation": a,
            "plane": p,
            "drift_deg": np.degrees(
                Rotation.from_matrix(R @ samples[0][2].T).magnitude()
            ),
            "margin_deg": np.degrees(min(v[-1] for v in samples[: i + 1])),
            "peak_stop_Nm": max(torques[: i + 1]),
            "z_mm": result["trace"][i][1],
        }


if __name__ == "__main__":
    folder, lib, source, data, out, deg, ms = sys.argv[1:]
    save(
        Path(out),
        "candidate_" + deg + "_" + ms,
        list(run(Path(folder), lib, Path(source), Path(data), int(deg), float(ms))),
    )
