"""CPU evidence generator. A completed run does not certify the body."""

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import (
    HAND,
    PROTOCOL,
    ROOT,
    SNU,
    SOURCE,
    compile_body,
    digest,
    independent,
    project,
)
from standing_cpu import controller, fit, torque_map, trial


def csv_file(path, fields, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def layout(m, folder):
    csv_file(
        folder / "joints.csv",
        "name joint qpos dof independent min max",
        (
            [
                m.joint(i).name,
                i,
                m.jnt_qposadr[i],
                m.jnt_dofadr[i],
                int(i in independent(m)),
                *m.jnt_range[i],
            ]
            for i in range(m.njnt)
        ),
    )
    csv_file(
        folder / "channels.csv",
        "name ctrl act tendon tendon_id",
        (
            [m.actuator(i).name, i, m.actuator_actadr[i], m.tendon(t).name, t]
            for i, t in enumerate(m.actuator_trnid[:, 0])
        ),
    )
    csv_file(
        folder / "constraints.csv",
        "dependent source c0 c1 c2 c3 c4",
        (
            [m.joint(a).name, m.joint(b).name if b >= 0 else "constant", *coef[:5]]
            for a, b, coef in zip(m.eq_obj1id, m.eq_obj2id, m.eq_data)
        ),
    )
    csv_file(
        folder / "contacts.csv",
        "geom1 geom2",
        ([m.geom(a).name, m.geom(b).name] for a, b in zip(m.pair_geom1, m.pair_geom2)),
    )
    inertia = np.zeros((3, 3))
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    for i in range(1, m.nbody):
        R = d.ximat[i].reshape(3, 3)
        off = d.xipos[i] - d.subtree_com[1]
        inertia += R @ np.diag(m.body_inertia[i]) @ R.T + m.body_mass[i] * (
            np.eye(3) * (off @ off) - np.outer(off, off)
        )
    return {
        "nq": m.nq,
        "nv": m.nv,
        "joints": m.njnt,
        "independent": len(independent(m)),
        "nu": m.nu,
        "na": m.na,
        "tendons": m.ntendon,
        "pairs": m.npair,
        "equalities": m.neq,
        "mass_kg": m.body_mass.sum(),
        "default_com_m": d.subtree_com[1].tolist(),
        "default_inertia_kg_m2": inertia.tolist(),
        "default_contacts": [
            [m.geom(c.geom1).name, m.geom(c.geom2).name, c.dist] for c in d.contact
        ],
    }


def held_gain(m, d, folder):
    basis = project(m, d)
    passive, gain = torque_map(m, d)
    torque = basis.T @ gain
    names = [m.joint(i).name for i in independent(m)]
    rows = []
    errors = []
    for i in range(m.nu):
        d.act[:] = 0
        d.act[m.actuator_actadr[i]] = 0.5
        mj.mj_forward(m, d)
        measured = basis.T @ (d.qfrc_actuator - passive)
        errors.append(max(abs(measured - 0.5 * torque[:, i])))
        k = int(np.argmax(abs(measured)))
        rows.append(
            [
                m.actuator(i).name,
                names[k],
                measured[k],
                measured[names.index("flexion_r")],
                measured[names.index("flexion_l")],
                errors[-1],
            ]
        )
    csv_file(
        folder / "isometric.csv",
        "muscle largest_axis moment_Nm right_wrist_Nm left_wrist_Nm residual_Nm",
        rows,
    )
    if not np.isfinite(errors).all() or max(errors) > 1e-8:
        raise ValueError("isolated activation mismatch")
    return {
        "peak_error_Nm": max(errors),
        "rank": int(np.linalg.matrix_rank(torque)),
        "negligible_at_pose": [r[0] for r in rows if abs(r[2]) < 1e-6],
        "index_FDP_wrist_Nm": {
            r[0]: r[3:5] for r in rows if r[0] in ("FDP2", "FDP2_left")
        },
    }


def thumb_scan(m, reference, folder):
    rows = []
    errors = []
    symmetry = []
    for angle in (-20, 0, 20):
        d = mj.MjData(m)
        for s in "rl":
            for name in ("cmc_flexion", "cmc_abduction", "mp_flexion"):
                d.joint(name + "_" + s).qpos[0] = np.radians(angle)
        project(m, d)
        q = d.qpos.copy()
        ref = mj.MjData(reference)
        ref.qpos[:] = q
        mj.mj_forward(reference, ref)
        np.testing.assert_allclose(
            d.qacc, ref.qacc, rtol=0, atol=PROTOCOL["max_probe_acceleration_change_SI"]
        )
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        for axis in ("cmc_flexion", "cmc_abduction", "mp_flexion"):
            for part in ("ADPt", "ADPo", "APB", "FPB"):
                arms = []
                for s in "rl":
                    j = m.joint(axis + "_" + s).id
                    name = "thumb_" + s + "_" + part
                    t = m.tendon(name).id
                    arm = -J[t, m.jnt_dofadr[j]]
                    arms.append(arm)
                    samples = []
                    for eps in (-1e-6, 1e-6):
                        d.qpos[:] = q
                        d.qpos[m.jnt_qposadr[j]] += eps
                        mj.mj_forward(m, d)
                        samples.append(d.ten_length[t])
                    err = abs(arm - (samples[0] - samples[1]) / 2e-6)
                    errors.append(err)
                    rows.append([angle, name, axis, arm, err])
                symmetry.append(abs(arms[0] - arms[1]))
    csv_file(folder / "thumb.csv", "angle_deg path axis signed_arm_m fd_error_m", rows)
    if (
        not np.isfinite(errors + symmetry).all()
        or max(errors + symmetry) > PROTOCOL["max_derivative_error_m"]
    ):
        raise ValueError("thumb mirror or derivative mismatch")
    return {
        "paths": 8,
        "checks": len(rows),
        "peak_fd_error_m": max(errors),
        "mirror_delta_m": max(symmetry),
    }


def probe_scan(m, reference, folder):
    rows = []
    diffs = []
    changes = []
    ids = independent(m)
    names = [m.joint(i).name for i in ids]
    probes = [i for i in range(m.ntendon) if m.tendon(i).name.startswith("probe_")]
    if len(probes) != 14:
        raise ValueError("probe count")
    for hip, knee, spread, rotation in [
        (6, 12, 0, 0),
        (45, 60, 0, 0),
        (90, 90, 0, 0),
        (105, 115, 0, 0),
        (45, 60, 25, 20),
        (90, 90, 25, 20),
        (105, 115, 25, 20),
    ]:
        d = mj.MjData(m)
        for side in "rl":
            for key, v in zip(
                ("hip_flexion", "knee_angle", "hip_adduction", "hip_rotation"),
                (hip, knee, -spread, -rotation),
            ):
                d.joint(key + "_" + side).qpos[0] = np.radians(v)
        P = project(m, d)
        q = d.qpos.copy()
        lengths = d.ten_length.copy()
        limits = m.jnt_range[1:]
        pos = q[m.jnt_qposadr[1:]]
        violation = float(
            max(0, np.max(limits[:, 0] - pos), np.max(pos - limits[:, 1]))
        )
        ref = mj.MjData(reference)
        ref.qpos[:] = q
        mj.mj_forward(reference, ref)
        changes.append(max(abs(d.qacc - ref.qacc)))
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        analytic = J @ P
        for side in "rl":
            for axis in ("hip_flexion", "hip_adduction", "hip_rotation", "knee_angle"):
                joint = axis + "_" + side
                col = names.index(joint)
                checks = []
                for eps in (1e-5, 1e-6):
                    pair = []
                    for sign in (-1, 1):
                        d.qpos[:] = q
                        d.joint(joint).qpos[0] += sign * eps
                        project(m, d)
                        pair.append(d.ten_length.copy())
                    checks.append((pair[1] - pair[0]) / (2 * eps))
                for k in probes:
                    name = m.tendon(k).name
                    if not name.startswith("probe_" + side.upper() + "_"):
                        continue
                    err = max(abs(x[k] - analytic[k, col]) for x in checks)
                    diffs.append(err)
                    rows.append(
                        [
                            hip,
                            knee,
                            spread,
                            rotation,
                            name,
                            joint,
                            lengths[k],
                            -analytic[k, col],
                            err,
                            violation,
                        ]
                    )
    csv_file(
        folder / "geometry.csv",
        "hip_deg knee_deg abduction_deg external_deg path axis length_m signed_arm_m fd_error_m limit_excess_SI",
        rows,
    )
    if (
        not np.isfinite(diffs + changes).all()
        or max(diffs) > PROTOCOL["max_derivative_error_m"]
        or max(changes) > PROTOCOL["max_probe_acceleration_change_SI"]
    ):
        raise ValueError("probe derivatives or neutrality failed")
    return {
        "paths": len(probes),
        "checks": len(rows),
        "peak_fd_error_m": max(diffs),
        "max_acc_delta": max(changes),
        "out_of_bounds_rows": sum(row[-1] > 1e-6 for row in rows),
    }


def run(out, donor):
    out.mkdir(parents=True, exist_ok=False)
    base = SOURCE.parent.parent
    files = [
        p
        for p in sorted(base.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    ]
    report = {
        "scope": "diagnostic_cpu_only",
        "accepted": False,
        "python": platform.python_version(),
        "versions": {
            n: importlib.metadata.version(n)
            for n in ("numpy", "scipy", "mujoco", "musclemimic-models")
        },
        "assets_sha256": hashlib.sha256(
            json.dumps([(str(p.relative_to(base)), digest(p)) for p in files]).encode()
        ).hexdigest(),
        "scripts": {
            p.name: digest(p) for p in sorted((ROOT / "scripts").glob("*cpu.py"))
        },
        "inventory_sha256": digest(ROOT / "handbook/body-inventory.csv"),
        "protocol": PROTOCOL,
        "variants": {},
    }
    for full in (False, True):
        m = compile_body(full)
        folder = out / str(m.nu)
        folder.mkdir()
        record = layout(m, folder)
        report["variants"][str(m.nu)] = record
        d, residual = fit(m)
        if (
            not np.isfinite(residual).all()
            or max(abs(residual)) > PROTOCOL["max_projected_static_residual_SI"]
        ):
            raise ValueError("projected static balance failed")
        np.savez(folder / "start.npz", qpos=d.qpos, qvel=d.qvel, act=d.act, ctrl=d.ctrl)
        record["static"] = {
            "root_N": max(abs(residual[:3])),
            "root_Nm": max(abs(residual[3:6])),
            "joint_Nm": max(abs(residual[6:])),
            "height_m": d.qpos[2],
        }
        record["activation"] = held_gain(m, copy.copy(d), folder)
        record["trials"] = {}
        for ms in PROTOCOL["physics_steps_ms"]:
            m.opt.timestep = 0.001 * ms
            for mode, policy in [("constant", None), ("feedback", controller(m, d))]:
                key = f"{mode}_{ms}ms"
                result, trace = trial(m, d, policy)
                record["trials"][key] = result
                csv_file(
                    folder / (key + ".csv"),
                    "time_s x_m y_m z_m speed_m_s left_N right_N min_contact_m",
                    trace,
                )
        m.opt.timestep = 0.002
        print(m.nu, record["trials"], flush=True)
    if donor is not None:
        report["donor_files"] = {**SNU, **HAND}
        probe = compile_body(True, donor)
        report["geometry"] = probe_scan(probe, m, out)
        report["thumb"] = thumb_scan(probe, m, out)
    (out / "manifest.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--donor", type=Path)
    args = parser.parse_args()
    run(args.out, args.donor)
