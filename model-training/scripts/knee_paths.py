"""Compare rigid site export with MASS blended intermediate waypoints."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from body_cpu import add_probes, fixture, independent, project
from scipy.spatial.transform import Rotation


def path_length(points):
    return np.linalg.norm(np.diff(points, axis=0), axis=1).sum()


def blend(rest, hip, knee):
    # MASS Muscle::AddAnchor, endpoints excluded by Character.cpp.
    # For the two interior points the nearest joint is the knee.
    dist = np.stack([np.linalg.norm(rest - j, axis=1) for j in (hip, knee)], axis=1)
    if not np.all((dist[1:3, 1] < 0.08) & (dist[1:3, 1] < dist[1:3, 0])):
        raise ValueError("anchor mismatch")
    w = dist ** (-0.5)
    weights = w[:, 1] / w.sum(axis=1)
    weights[[0, 3]] = [0, 1]
    return weights[:, None]


def compare(folder):
    spec = fixture()
    add_probes(spec, folder)
    m = spec.compile()
    body = ET.parse(folder / "snu-body.xml")
    rows = []
    for side in "RL":

        def pos(name):
            return np.fromstring(body.find(f".//*[@name='{name}']").get("pos"), sep=" ")

        knee = pos("Tibia" + side)
        native = np.stack([pos(f"{side}_Popliteus_{i}") for i in range(4)])
        native[2:] += knee
        wn = blend(native, np.zeros(3), knee)
        d = mj.MjData(m)
        project(m, d)
        fem = d.body("femur_" + side.lower())
        tib = d.body("tibia_" + side.lower())
        rest = np.stack([d.site(f"probe_{side}_Popliteus_{i}").xpos for i in range(4)])
        wh = blend(rest, fem.xpos, tib.xpos)
        local = (rest - tib.xpos) @ tib.xmat.reshape(3, 3)
        name = "knee_angle_" + side.lower()

        def lengths(q):
            d.joint(name).qpos[0] = q
            project(m, d)
            moved = local @ tib.xmat.reshape(3, 3).T + tib.xpos
            rigid = d.ten_length[m.tendon("probe_" + side + "_Popliteus").id]
            alt = Rotation.from_rotvec([0, q, 0]).apply(native - knee) + knee
            return np.array(
                [
                    path_length(np.vstack([native[:2], alt[2:]])),
                    path_length(native + wn * (alt - native)),
                    rigid,
                    path_length(rest + wh * (moved - rest)),
                ]
            )

        for angle in range(1, 121):
            q = np.deg2rad(angle)
            if not (m.joint(name).range[0] <= q <= m.joint(name).range[1]):
                raise ValueError("ROM")

            def arm(h):
                return (lengths(q - h) - lengths(q + h)) / (2 * h)

            values = arm(4e-6)
            err = max(abs(values - arm(1e-6)))
            d.joint(name).qpos[0] = q
            v = project(m, d)[:, list(independent(m)).index(m.joint(name).id)]
            moved = local @ tib.xmat.reshape(3, 3).T + tib.xpos
            path = rest + wh * (moved - rest)
            vel = []
            for point, weight in zip(moved, wh[:, 0]):
                J = np.empty((3, m.nv))
                mj.mj_jac(m, d, J, None, point, tib.id)
                vel.append(weight * (J @ v))
            segments = np.diff(path, axis=0)
            unit = segments / np.linalg.norm(segments, axis=1)[:, None]
            contributions = -np.sum(unit * np.diff(vel, axis=0), axis=1)
            analytic = contributions.sum()
            rows.append(
                [side, angle, *values, err, abs(analytic - values[3]), *contributions]
            )
    return rows
