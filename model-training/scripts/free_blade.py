"""Preserve the humerus in 6D while varying the right girdle. No external force."""

import csv
import sys
from pathlib import Path

import fcl
import mujoco as mj
import numpy as np
from body_rollout import Body, Exact, arms, install
from body_variant import AC, GH, SC
from joint_source import host
from joint_start import Joint, solve
from native_contact import wrist
from native_report import save
from rib_blade import mesh
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from shoulder_motor import Bank
from shoulder_seed import Transfer

KEYS = [k + "_r" for k in SC + AC + GH]


def err(d, x, R):
    p, U = host(d, "humerus_r")
    return np.r_[p - x, Rotation.from_matrix(R.T @ U).as_rotvec()]


def project(m, d, n):
    x, R = host(d, "humerus_r")
    idx = [m.joint(k).qposadr[0] for k in KEYS]
    low, high = np.stack([m.joint(k).range for k in KEYS]).T
    seed = d.qpos[idx].copy()
    mask = np.isin(m.eq_obj2id, [m.joint(k).id for k in KEYS])
    masters = m.jnt_qposadr[m.eq_obj2id[mask]]
    dep = m.jnt_qposadr[m.eq_obj1id[mask]]
    coef = m.eq_data[mask, :5]

    def cost(z):
        d.qpos[idx] = z
        d.qpos[dep] = m.qpos0[dep] + (
            coef * (d.qpos[masters] - m.qpos0[masters])[:, None] ** np.arange(5)
        ).sum(1)
        mj.mj_kinematics(m, d)
        return err(d, x, R)

    yield 0, seed, x, R, 0
    for i, r in enumerate(qmc.Halton(8, seed=74).random(n), 1):
        a = low + (high - low) * r
        z = seed + (a - seed) * [0.15, 0.5, 1.0][i % 3]
        fit = least_squares(
            cost,
            z,
            bounds=(low, high),
            gtol=1e-12,
            ftol=1e-12,
            xtol=1e-12,
            max_nfev=160,
        )
        yield i, fit.x, x, R, max(abs(fit.fun))


def run(folder, lib, source, deg, n):
    body = Body(folder, lib, "chart")
    body.fiber_start = "static"
    drive = Joint(folder)
    drive.include_levator = True

    def add(s):
        wrist(s)
        drive.add(s)

    ex = Exact(folder, free_shoulders="chart", probe_hook=add)
    install(ex)
    m = ex.m
    d = mj.MjData(m)
    with (source / "pose.csv").open() as f:
        (row,) = [
            r
            for r in csv.DictReader(f)
            if r["mode"] == "landmark" and int(r["target"]) == deg
        ]
    body.initial["shoulder_elv_r"] = np.radians(float(row["command_deg"]))
    body.initial["elv_angle_r"] = np.radians(float(row["command_plane_deg"]))
    pose = Transfer(folder, chart="source")(body, ex)
    d.qpos[:7] = body.root
    ex.forward(d, pose)
    rib, _ = mesh(m, d, "torso_geom_13")
    shoulder = host(d, "scapula_r")[1]
    drive.ids = [m.tendon(k).id for k in drive.forces]
    banks = []
    for side in "rl":
        ids = np.array(
            [i for i, k in enumerate(drive.forces) if k.endswith("_" + side)]
        )
        bank = Bank(folder, [list(drive.forces)[i][6:-2] for i in ids])
        if bank.verify() > 1e-4:
            raise ValueError("copy")
        banks.append((ids, bank))
    ix = [ex.names.index(k) for k in KEYS + ["elbow_flex_r", "pro_sup_r"]]
    for i, z, x, R, residual in project(m, d, n):
        out = {
            "sample": i,
            "pose_error": residual,
            "accepted_ik": int(residual <= 1e-8),
            "drift_deg": "",
            "rib_mm": "",
            "girdle": "",
            "upper": "",
            "relaxed": "",
            "hypothetical_N": "",
            "directional_gap": "",
            "bottleneck": "",
            "peak_gain": "",
            "base_work": "",
            "demand_work": "",
            "worst": "",
            "margin_deg": "",
            **dict(zip(KEYS, z, strict=True)),
        }
        if residual > 1e-8:
            yield out
            continue
        B = ex.forward(d, pose | dict(zip(KEYS, z, strict=True)))
        if max(abs(err(d, x, R))) > 1e-8:
            raise ValueError("FK")
        blade, _ = mesh(m, d, "scapula_r")
        rec = fcl.DistanceResult()
        gap = fcl.distance(
            rib, blade, fcl.DistanceRequest(enable_nearest_points=True), rec
        )
        drift = np.degrees(
            Rotation.from_matrix(shoulder.T @ host(d, "scapula_r")[1]).magnitude()
        )
        body.routes.apply(m, d)
        A = np.vstack([arms(m, d, B)[body.ids], drive.matrix(m, d) @ B]).T[ix]
        target = (B.T @ (d.qfrc_bias - d.qfrc_passive))[ix]
        L = d.actuator_length[body.ids].copy()
        lengths = d.ten_length[drive.ids]
        limits = []
        for level in [0.0, 1.0]:
            F = np.empty(438)
            F[:416] = body.equilibrate(L, np.full(416, level))[1]
            for ids, bank in banks:
                F[416 + ids] = bank.forces(lengths[ids], max(0.01, level))[:, 0]
            limits.append(F)
        if np.any(limits[1] < limits[0] - 1e-6):
            raise ValueError("reversed")
        for k, key in [(5, "girdle"), (10, "upper")]:
            r, bound = solve(A[:k], *limits, target[:k])[2:4]
            if abs(np.linalg.norm(r) - bound) > 1e-6:
                raise ValueError("dual")
            out[key] = bound
        if bound > 1e-6:
            u = -r / np.linalg.norm(r)
            max_work = (u @ A) * (limits[1] - limits[0])
            out.update(
                directional_gap=bound,
                bottleneck=(body.case.names + list(drive.forces))[max_work.argmax()],
                peak_gain=np.maximum(max_work, 0).sum(),
                base_work=u @ A @ limits[0],
                demand_work=u @ target,
            )
        if gap > 1e-8:
            a, b = rec.nearest_points
            if abs(np.linalg.norm(b - a) - gap) > 1e-8:
                raise ValueError("nearest")
            J = np.zeros((3, m.nv))
            mj.mj_jac(m, d, J, None, b, m.body("scapula_r").id)
            col = (b - a) @ J @ B[:, ix] / gap
            M = np.column_stack([A * (limits[1] - limits[0]), col])
            ans = lsq_linear(
                M,
                target - A @ limits[0],
                bounds=(np.zeros(439), np.r_[np.ones(438), np.inf]),
                method="bvls",
                max_iter=1500,
            )
            if not ans.success or np.linalg.norm(ans.fun) > bound + 1e-6:
                raise ValueError("normal")
            out.update(relaxed=np.linalg.norm(ans.fun), hypothetical_N=ans.x[-1])
        margin = min(
            min(a - lo, hi - a)
            for a, (lo, hi) in zip(z, [m.joint(k).range for k in KEYS], strict=True)
        )
        out.update(
            drift_deg=drift,
            rib_mm=max(0, gap) * 1000,
            worst=ex.names[ix[np.argmax(abs(r))]],
            margin_deg=np.degrees(margin),
        )
        yield out


if __name__ == "__main__":
    folder, lib, source, out, deg, n = sys.argv[1:]
    save(
        Path(out),
        "blade_" + deg,
        list(run(Path(folder), lib, Path(source), int(deg), int(n))),
    )
