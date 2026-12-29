"""Inspect native knee coupling, spring work and transmission accuracy.

Project only a separate measurement scratch body, never a rollout state.
All translations are in mm, angles in degrees, power integrals in joules.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from motionlab.body.physics import arms, independent, mj, model, project
from motionlab.data.artifacts import store, write_csv
from motionlab.data.search import initial
from .anatomy import assemble, source
from .source import MONO, CROSS


def coupling(m):
    return np.array(
        [
            i
            for i, j in enumerate(m.eq_obj2id)
            if j >= 0 and m.joint(j).name in ("knee_angle_r", "knee_angle_l")
        ]
    )


def passive(m, d, j):
    c = max(0.0, m.tendon_lengthspring[j, 0] - d.ten_length[j])
    a = m.tendon_stiffness[j]
    b = -m.tendon_stiffnesspoly[j, 0]
    return a * c + b * c * c, a * c * c / 2 + b * c**3 / 3


def compare(m, data):
    """Use the donor in the coordinate system and range in which it is defined."""
    d = mj.MjData(m)
    records = []
    for side in "rl":
        d.qpos[:] = m.qpos0
        knee = m.joint("knee_angle_" + side).id
        k = list(independent(m)).index(knee)
        ids = [m.actuator(n + "_" + side).id for n in MONO + CROSS]
        j = m.tendon("thigh_calf_" + side).id
        origin = data["lengths_" + side][0]
        for i, q in enumerate(data["angle"]):
            d.qpos[m.jnt_qposadr[knee]] = q
            B = project(m, d)
            fem = d.body("femur_" + side)
            tib = d.body("tibia_" + side)
            pat = d.body("patella_" + side)
            first = fem.xmat.reshape(3, 3).T
            tibia = first @ (tib.xpos - fem.xpos)
            rotation = first @ tib.xmat.reshape(3, 3)
            motion = Rotation.from_matrix(rotation @ data["tibia_rot_" + side][i].T)
            patella = first @ (pat.xpos - fem.xpos)
            if i == 0:
                neutral = d.actuator_length[ids].copy()
            lengths = d.actuator_length[ids] - neutral
            err = lengths - data["lengths_" + side][i] + origin
            levers = arms(m, d, B)[ids, k]
            force, potential = passive(m, d, j)
            row = dict(
                side=side,
                angle=np.degrees(q),
                tibia_mm=np.linalg.norm(tibia - data["tibia_xyz_" + side][i]) * 1000,
                rotation_deg=np.degrees(motion.magnitude()),
                patella_mm=np.linalg.norm(patella - data["patella_xyz_" + side][i])
                * 1000,
                within_knots=int(q <= data["knots_" + side]),
                mono_mm=max(abs(err[: len(MONO)])) * 1000,
                force_N=force,
                energy_J=potential,
            )
            dq = 1e-6
            if i and i < len(data["angle"]) - 1:
                test = mj.MjData(m)

                def measure(offset):
                    test.qpos[:] = d.qpos
                    test.qpos[m.jnt_qposadr[knee]] += offset
                    project(m, test)
                    return test.actuator_length[ids].copy(), passive(m, test, j)[1]

                prev, e0 = measure(-dq)
                nxt, e1 = measure(dq)
                row["virtual_work_nm"] = abs(
                    (d.qfrc_spring @ B)[k] + (e1 - e0) / (2 * dq)
                )
                row["moment_arm_fd_mm"] = 1000 * max(
                    abs(levers + (nxt - prev) / (2 * dq))
                )
            else:
                row.update(virtual_work_nm="", moment_arm_fd_mm="")
            for muscle, value in zip(MONO + CROSS, levers, strict=True):
                row[muscle + "_arm_mm"] = 1000 * value
            records.append(row)
    return records


def audit(m, path):
    """Replay the original excitation commands without changes or a policy."""
    with np.load(path, allow_pickle=False) as f:
        trace = f["states"]
        controls = f["u"]
    d = initial(m, trace[0])
    scratch = mj.MjData(m)
    eq = coupling(m)
    linked = m.eq_obj1id[eq]
    long = m.jnt_type[linked] == mj.mjtJoint.mjJNT_SLIDE
    axes = m.jnt_qposadr[linked]
    pat = np.array(["beta" in m.joint(i).name for i in linked])
    ids = [m.actuator(n + "_" + side).id for side in "rl" for n in MONO]
    work = np.zeros(len(eq))
    positive = 0.0
    rows = []
    for i, u in enumerate(controls):
        d.ctrl[:] = u
        for _ in range(5):
            mj.mj_step(m, d)
            force = d.efc_force[eq]
            vel = d.efc_vel[eq]
            if (
                not np.array_equal(d.efc_id[eq], eq)
                or (d.efc_type[eq] != mj.mjtConstraint.mjCNSTR_EQUALITY).any()
            ):
                raise ValueError("Unexpected equation order")
            delivered = force * vel * m.opt.timestep
            work += delivered
            positive += np.maximum(delivered, 0.0).sum()
        mj.mj_forward(m, d)
        np.testing.assert_allclose(
            np.r_[d.qpos, d.qvel, d.act], trace[i + 1], atol=1e-8, rtol=0
        )
        scratch.qpos[:] = d.qpos
        project(m, scratch)
        diff = abs(scratch.qpos[axes] - d.qpos[axes])
        muscle = abs(scratch.actuator_length[ids] - d.actuator_length[ids]) * 1000
        rows.append(
            dict(
                tick=i + 1,
                patella_mm=1000 * diff[long & pat].max(),
                tibia_mm=1000 * diff[long & ~pat].max(),
                rotation_deg=np.degrees(diff[~long].max()),
                muscle_mm=muscle.max(),
                peak_coupling_N=abs(d.efc_force[eq[long & pat]]).max(),
                cum_constraint_work_J=work.sum(),
                cum_positive_J=positive,
            )
        )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--standard", type=Path)
    p.add_argument("--episodes", type=Path, nargs="*", default=[])
    p.add_argument("--search", nargs="*", type=Path, default=[])
    a = p.parse_args()
    a.out.mkdir(exist_ok=False, parents=True)
    data = source(a.archive)
    m = assemble(data)
    motion = compare(m, data)
    write_csv(a.out / "chart.csv", motion)
    labels = [k for k in motion[0] if k.endswith(("_mm", "_nm", "_deg", "_J", "_N"))]

    def maximum(rows, keys):
        return {k: max(float(r[k]) for r in rows if r[k] != "") for k in keys}

    info = dict(chart=maximum(motion, labels))
    from motionlab.body.subjects import Shape

    todo = [(m, d / "movement.npz", d.name) for d in a.search]
    if a.standard:
        todo.append((model(), a.standard, a.standard.parent.name))
    for ep in a.episodes:
        width, *ratios = map(float, ep.stem.split("-"))
        if len(ratios) != 3 or width <= 0:
            raise ValueError("Expected one file per measured body")
        todo.append((assemble(data, Shape(*ratios)), ep, ep.stem))
    for body, path, label in todo:
        if label in info:
            raise ValueError("Repeated case")
        records = audit(body, path)
        write_csv(a.out / (label + ".csv"), records)
        info[label] = maximum(
            records,
            ["patella_mm", "tibia_mm", "rotation_deg", "muscle_mm", "peak_coupling_N"],
        )
        info[label].update(
            net_J=records[-1]["cum_constraint_work_J"],
            positive_J=records[-1]["cum_positive_J"],
        )
    store(a.out / "summary.json", info)
    print(info)


if __name__ == "__main__":
    main()
