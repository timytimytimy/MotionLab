"""Paired segment and independent-coordinate audits. Distances in m, angles in radians."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from lumbar_chart import restore_chart
from mechanics import project
from paired_mechanics import FILES, digest
from scipy.spatial.transform import Rotation
from side_check import correct
from trunk_frames import variant


def checked(folder, group):
    f, h = FILES[group]
    if digest(folder / f) != h:
        raise ValueError(f)
    return folder / f


def offset_only(m, folder):
    root = ET.parse(checked(folder, "leg"))
    for s in "rl":
        joint = root.find(f".//CustomJoint[@name='patellofemoral_{s}']")
        p, c = [
            np.fromstring(j.findtext("translation"), sep=" ")
            for j in joint.iter("PhysicalOffsetFrame")
        ]
        b = m.body("patella_" + s)
        if not (np.allclose(c, 0) and np.allclose(p[:2], b.pos[:2]) and b.pos[2] == 0):
            raise ValueError("review patella frames")
        b.pos[:] = p


def model(folder):
    m = variant(folder)
    correct(m)
    restore_chart(m, folder)
    return m


def local(a, b):
    x, R = a
    y, S = b
    return R.T @ (y - x), R.T @ S


def host(d, n):
    b = d.body(n)
    return b.xpos.copy(), b.xmat.reshape(3, 3).copy()


def transform(b, state):
    t = b.getTransformInGround(state)
    return t.p().to_numpy(), np.array(
        [[t.R().get(i, j) for j in range(3)] for i in range(3)]
    )


def error(u, v):
    return [
        1000 * np.linalg.norm(u[0] - v[0]),
        np.rad2deg(Rotation.from_matrix(u[1].T @ v[1]).magnitude()),
    ]


def tangent(a, b, h):
    return np.r_[
        (b[0] - a[0]) / (2 * h),
        Rotation.from_matrix(b[1] @ a[1].T).as_rotvec() / (2 * h),
    ]


def armature(folder, group):
    os.Logger.setLevelString("error")
    o = os.Model(str(checked(folder, group)))
    s = o.initSystem()
    if group == "leg":
        for side in "rl":
            for n in ("subtalar_angle", "mtp_angle"):
                o.getCoordinateSet().get(n + "_" + side).setLocked(s, False)
    for x in o.getCoordinateSet():
        if not x.getLocked(s):
            x.setValue(s, 0.0, False)
    return o, s


def couple(o, s):
    coords = o.getCoordinateSet()
    for x in o.getConstraintSet():
        c = os.CoordinateCouplerConstraint.safeDownCast(x)
        masters = c.getIndependentCoordinateNames()
        if masters.getSize() != 1:
            raise ValueError("coupler")
        v = coords.get(masters.get(0)).getValue(s)
        coords.get(c.getDependentCoordinateName()).setValue(
            s, c.getFunction().calcValue(os.Vector(1, v)), False
        )
    o.realizePosition(s)


def paired(folder, group):
    o, s = armature(folder, group)
    m = model(folder)
    d = mj.MjData(m)
    if group == "leg":
        tests = [
            ("hip_flexion", "pelvis", "femur"),
            ("hip_adduction", "pelvis", "femur"),
            ("hip_rotation", "pelvis", "femur"),
            ("knee_angle", "femur", "tibia"),
            ("knee_angle", "femur", "patella"),
            ("ankle_angle", "tibia", "talus"),
            ("subtalar_angle", "talus", "calcn"),
            ("mtp_angle", "calcn", "toes"),
        ]
    else:
        tests = [
            ("elv_angle", "ground", "humerus"),
            ("shoulder_rot", "ground", "humerus"),
            *[
                ("shoulder_elv", "ground", n)
                for n in ["clavicle", "scapula", "humerus"]
            ],
            ("elbow_flex", "humerus", "ulna"),
            ("pro_sup", "ulna", "radius"),
            *[
                (n, "radius", b)
                for n in ("deviation", "flexion")
                for b in ("proximal_row", "hand")
            ],
        ]
    for side in "rl":

        def hostname(n):
            return {"ground": "thorax", "pelvis": "pelvis"}.get(
                n, {"proximal_row": "lunate", "hand": "capitate"}.get(n, n) + "_" + side
            )

        def donor(n):
            return n if group == "arm" or n == "pelvis" else n + "_" + side

        mirror = np.diag([1, 1, -1 if group == "arm" and side == "l" else 1])
        for name, parent, body in tests:
            axis = name + "_" + side
            key = donor("elbow_flexion" if name == "elbow_flex" else name)
            c = o.getCoordinateSet().get(key)
            lo, hi = m.joint(axis).range
            L, H = max(lo, c.getRangeMin()), min(hi, c.getRangeMax())

            def sample(q):
                c.setValue(s, float(q), False)
                couple(o, s)
                o.realizePosition(s)
                if abs(c.getValue(s) - q) > 1e-6:
                    raise ValueError((key, q, c.getValue(s)))
                d.joint(axis).qpos[0] = q
                project(m, d)
                target = transform(o.getBodySet().get(donor(body)), s)
                if parent != "ground":
                    target = local(
                        transform(o.getBodySet().get(donor(parent)), s), target
                    )
                target = mirror @ target[0], mirror @ target[1] @ mirror
                actual = local(host(d, hostname(parent)), host(d, hostname(body)))
                return actual, target

            for q in np.linspace(L + 2e-5, H - 2e-5, 25):
                a, b = sample(q)
                h = 1e-5
                low = sample(q - h)
                high = sample(q + h)
                v, w = [tangent(low_pose, r, h) for low_pose, r in zip(low, high)]
                yield dict(
                    axis=axis,
                    body=body,
                    q=q,
                    source_range=[c.getRangeMin(), c.getRangeMax()],
                    host_range=[lo, hi],
                    err=error(a, b),
                    linear=1000 * np.linalg.norm(v[:3] - w[:3]),
                    angular=np.linalg.norm(v[3:] - w[3:]),
                    rates=[np.linalg.norm(t[3:]) for t in (v, w)],
                )
            sample(0.0)
    if group == "leg":
        offset_only(m, folder)
        for side in "rl":
            axis = "knee_angle_" + side
            c = o.getCoordinateSet().get(axis)
            parent = "femur"
            body = "patella"
            for q in np.linspace(0, 2.09439, 25):
                a, b = sample(q)
                yield dict(axis=axis, body="patella_offset_only", q=q, err=error(a, b))
            sample(0.0)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for g in ("leg", "arm"):
        for row in paired(folder, g):
            print(json.dumps(row, allow_nan=False), flush=True)
