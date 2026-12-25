"""Knee motion ablations, shoulder geometry and standing load diagnostics."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import add_probes, digest, fixture, independent, project
from body_variant import AC, GH, SC, lat_reference, mobilize, release
from knee_paths import blend, path_length
from scipy.optimize import linprog
from standing_cpu import controller, fit, torque_map, trial


def knee(folder):
    spec = fixture()
    add_probes(spec, folder)
    m = spec.compile()
    for s in "rl":
        d = mj.MjData(m)
        project(m, d)
        fem = d.body("femur_" + s)
        tib = d.body("tibia_" + s)
        rest = np.stack(
            [d.site(f"probe_{s.upper()}_Popliteus_{i}").xpos for i in range(4)]
        )
        w = blend(rest, fem.xpos, tib.xpos)
        local = (rest - tib.xpos) @ tib.xmat.reshape(3, 3)
        name = "knee_angle_" + s
        axial = "knee_angle_rotation3_" + s
        cols = [
            m.joint("knee_angle_" + k + s).qposadr[0]
            for k in ("translation1_", "translation2_", "rotation2_", "rotation3_")
        ]
        neutral = d.qpos[cols].copy()
        for mode, lock in [
            ("coupled", []),
            ("no_slide", [0, 1]),
            ("no_axial", [3]),
            ("hinge", [0, 1, 2, 3]),
        ]:

            def length(q, offset=0):
                d.joint(name).qpos[0] = q
                project(m, d)
                for j in lock:
                    d.qpos[cols[j]] = neutral[j]
                d.joint(axial).qpos[0] += offset
                mj.mj_kinematics(m, d)
                moved = local @ tib.xmat.reshape(3, 3).T + tib.xpos
                return path_length(rest + w * (moved - rest))

            h = 1e-6
            arms = []
            for angle in range(1, 121):
                q = np.radians(angle)
                arms.append((length(q - h) - length(q + h)) / (2 * h))
            q = np.radians(115)
            axial_arm = (length(q, -h) - length(q, h)) / (2 * h)
            yield dict(
                side=s,
                mode=mode,
                first_negative_deg=next(
                    (i + 1 for i, v in enumerate(arms) if v < 0), None
                ),
                arm115_mm=arms[114] * 1000,
                partial_axial115_mm=axial_arm * 1000,
            )


def cables(s, folder, *, complete=False):
    path = folder / "shoulder.osim"
    if (
        digest(path)
        != "9342ecc5534a533e78ac2efcc72ab6377a5220a71bda1c25f5675ba51e9d8e16"
    ):
        raise ValueError("TSM donor")
    forces = {}
    for a in ET.parse(path).iter("Millard2012EquilibriumMuscle"):
        label = a.get("name")
        points = list(a.iter("PathPoint"))
        owners = {p.findtext("socket_parent_frame").split("/")[-1] for p in points}
        if complete:
            if owners not in ({"thorax", "scapula"}, {"thorax", "clavicle"}):
                continue
        elif not label.startswith(
            ("Trapezius", "Rhomboideus", "SerratusAnterior", "PectoralisMinor")
        ):
            continue
        if len(points) != 2 or a.findtext(".//wrap_object") != "Thorax":
            raise ValueError(label)
        for side in "rl":
            name = "probe_" + label + "_" + side
            tendon = s.add_tendon(name=name, stiffness=0, damping=0)
            for i, node in enumerate(points):
                owner = node.findtext("socket_parent_frame").split("/")[-1]
                pos = np.fromstring(node.findtext("location"), sep=" ")
                if side == "l":
                    pos[2] *= -1
                dest = owner if owner == "thorax" else owner + "_" + side
                s.body(dest).add_site(name=name + str(i), pos=pos, size=[0.001, 0, 0])
                if i:
                    tendon.wrap_geom(
                        "thorax_ellipsoid" + ("_left" if side == "l" else ""), ""
                    )
                tendon.wrap_site(name + str(i))
            forces[name] = float(a.findtext("max_isometric_force"))
    if len(forces) != (22 if complete else 20):
        raise ValueError("missing shoulder paths")
    return forces


def capacity(A):
    pairs = []
    for j in range(5):
        pair = []
        for sign in [-1, 1]:
            res = linprog(
                -sign * A[j], A_eq=np.delete(A, j, 0), b_eq=np.zeros(7), bounds=(0, 1)
            )
            if not res.success:
                raise RuntimeError(res.message)
            pair.append(abs(res.fun))
        pairs.append(pair)
    return pairs


def shoulder(m, forces):
    for side in "rl":
        d = mj.MjData(m)
        ids = np.array([m.joint(k + "_" + side).id for k in SC + AC + GH])
        adr = m.jnt_qposadr[ids]
        d.qpos[adr[:5]] = m.jnt_range[ids[:5]].mean(axis=1)
        d.qpos[adr[5:]] = [0, 1, 0]
        C = project(m, d)[:, [list(independent(m)).index(i) for i in ids]]
        A = C.T @ torque_map(m, d)[1]
        J = np.empty((m.ntendon, m.nv))
        mj.mju_sparse2dense(J, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        keys = [n for n in forces if n.endswith("_" + side)]
        ix = [m.tendon(n).id for n in keys]
        B = -J[ix] @ C
        wrapped = [key for key, i in zip(keys, ix) if d.ten_wrapnum[i] > 2]
        fd = []
        for k in adr:
            x = d.qpos[k]

            def sample(delta):
                d.qpos[k] = x + delta
                project(m, d)
                return d.ten_length[ix].copy()

            fd.append((sample(-1e-6) - sample(1e-6)) / 2e-6)
            d.qpos[k] = x
        err = np.max(abs(B.T - np.array(fd)))
        if err > 1e-7:
            raise ValueError(err)
        yield dict(
            side=side,
            wrapped=wrapped,
            fd_error_m=err,
            stock_Nm=capacity(A),
            cable_bound_Nm=capacity(
                np.column_stack([A, B.T * np.array([forces[n] for n in keys])])
            ),
        )


def load_trial(m):
    for ms in (2, 1):
        m.opt.timestep = ms * 0.001
        d, r = fit(m)
        pol = controller(m, d)
        for mass in (0, 5):
            # Same initial state. Apply one symmetric downward load step at t=0.
            for side in "rl":
                d.xfrc_applied[m.body("lunate_" + side).id, 2] = -mass * 9.81 / 2
            result, _ = trial(m, d, pol)
            yield dict(
                step_ms=ms,
                total_kg_equivalent=mass,
                max_initial_residual=float(max(abs(r))),
                **result,
            )


def report(folder):
    s = fixture()
    mobilize(s)
    release(s)
    forces = cables(s, folder)
    m = s.compile()
    lat_reference(m)
    return dict(
        knee=list(knee(folder)),
        shoulder=list(shoulder(m, forces)),
        baseline=list(load_trial(fixture().compile())),
        variant=list(load_trial(m)),
    )


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
