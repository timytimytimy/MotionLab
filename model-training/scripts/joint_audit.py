"""Full chart audit including polynomial preimages, mirrored axes and off-centre wrench pullbacks."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from joint_source import digest, model
from lumbar_chart import chart
from mechanics import independent, project
from numpy.polynomial import Polynomial

MYO = "7ae9a670f7a529985c352c938f627740f2d4d525130ce724a159c712564d4ee6"


def intervals(bounds, conditions):
    # All connected components with nonzero width, not just the first violation.
    low, high = bounds
    knots = [low, high]
    for f, limits in conditions:
        for x in limits:
            knots.extend(
                float(v.real)
                for v in (f - x).roots()
                if abs(v.imag) < 1e-10 and low < v.real < high
            )
    out = []
    knots = sorted(set(knots))
    for a, b in zip(knots, knots[1:]):
        if all(lo <= f((a + b) * 0.5) <= hi for f, (lo, hi) in conditions):
            if out and out[-1][1] == a:
                out[-1][1] = b
            else:
                out.append([a, b])
    return out


def limits(m, folder):
    factors = chart(folder)[0]
    child = {}
    out = {}
    for i in independent(m):
        conditions = []
        name = m.joint(i).name
        for k in np.flatnonzero(m.eq_obj2id == i):
            j = m.eq_obj1id[k]
            if not m.jnt_limited[j]:
                continue
            f = Polynomial(m.eq_data[k, :5])
            conditions.append((f, m.jnt_range[j]))
            child[j] = intervals(m.jnt_range[i], conditions[-1:])
        if name in factors:
            root = ET.parse(folder / "ch9.osim")
            coord = root.find(f".//Coordinate[@name='{name}']")
            conditions.append(
                (
                    Polynomial([0, 1]),
                    np.fromstring(coord.findtext("range"), sep=" ") * factors[name],
                )
            )
        out[i] = intervals(m.jnt_range[i], conditions)
    return out, child


def random_pose(m, d, domains, rng):
    for i, parts in domains.items():
        if not parts:
            raise ValueError(m.joint(i).name)
        lo, hi = max(parts, key=lambda v: v[1] - v[0])
        d.qpos[m.jnt_qposadr[i]] = rng.uniform(lo, hi)
    return project(m, d)


def work(m, domains, count=5):
    rng = np.random.default_rng(108)
    d = mj.MjData(m)
    worst = np.zeros((m.nv, 3))
    source = np.zeros((m.nv, 2))
    ids = independent(m)
    for _ in range(count):
        B = random_pose(m, d, domains, rng)
        P = np.column_stack([np.eye(m.nv)[:, :6], B])
        forces = rng.normal(size=(m.nbody, 3)) * 10
        torques = rng.normal(size=(m.nbody, 3))
        offsets = rng.normal(size=(m.nbody, 3)) * 0.04

        def positions():
            return d.xpos + np.einsum("ijk,ik->ij", d.xmat.reshape(-1, 3, 3), offsets)

        points = positions()
        forces[0] = torques[0] = 0
        tau = np.zeros(m.nv)
        for k in range(1, m.nbody):
            mj.mj_applyFT(m, d, forces[k], torques[k], points[k], k, tau)
        actual = P.T @ tau
        q = d.qpos.copy()
        rot = d.xmat.reshape(-1, 3, 3).copy()

        def step(v):
            d.qpos[:] = q
            mj.mj_integratePos(m, d.qpos, v, 1.0)
            mj.mj_kinematics(m, d)

        def sample(v, constrained):
            step(v)
            if constrained:
                project(m, d)
            return positions(), d.xmat.reshape(-1, 3, 3).copy()

        for constrained, mat, expect in [(False, np.eye(m.nv), tau), (True, P, actual)]:
            for j, col in enumerate(mat.T):
                index = j if not constrained or j < 6 else m.jnt_dofadr[ids[j - 6]]
                h = 1e-6
                v = np.eye(m.nv)[index] * h
                a, A = sample(-v, constrained)
                b, C = sample(v, constrained)
                omega = (C - A) @ rot.transpose(0, 2, 1) / (2 * h)
                w = omega[:, [2, 0, 1], [1, 2, 0]]
                observed = np.sum((b - a) * forces) / (2 * h) + np.sum(w * torques)
                err = abs(observed - expect[j])
                if constrained:
                    source[index] = np.maximum(
                        source[index], [err, abs(expect[j] - tau[index])]
                    )
                else:
                    # Recover the screw of the joint's own body from finite displacements.
                    joint = m.dof_jntid[index]
                    owner = m.jnt_bodyid[joint]
                    d.qpos[:] = q
                    mj.mj_kinematics(m, d)
                    axis = d.xaxis[joint]
                    centre = d.xanchor[joint]
                    velocity = (b[owner] - a[owner]) / (2 * h)
                    turn = m.jnt_type[joint] == mj.mjtJoint.mjJNT_HINGE
                    if index < 6:
                        errors = [err, 0, 0]
                    elif turn:
                        errors = [
                            err,
                            np.linalg.norm(w[owner] - axis),
                            np.linalg.norm(
                                velocity - np.cross(axis, points[owner] - centre)
                            ),
                        ]
                    else:
                        errors = [
                            err,
                            np.linalg.norm(velocity - axis),
                            np.linalg.norm(w[owner]),
                        ]
                    worst[index] = np.maximum(worst[index], errors)
    return worst, source


def inventory(folder, models):
    m = model(folder)
    domains, child = limits(m, folder)
    errors, dual = work(m, domains)
    p = models / "arm/assets/myoarm_r_chain.xml"
    if digest(p) != MYO:
        raise ValueError(p)
    root = ET.parse(p)
    branch = {x.get("name"): x for x in root.iter("joint")}
    upstream = {x: y for y in root.iter() for x in y}
    for i in range(m.njnt):
        joint = m.joint(i)
        name = joint.name
        b = m.body(joint.bodyid[0])
        k = np.flatnonzero(m.eq_obj1id == i)
        parent = m.eq_obj2id[k[0]] if k.size else None
        fixed = parent is not None and parent < 0
        dof = joint.dofadr[0]
        rows = slice(dof, dof + (1 if i else 6))
        record = dict(
            name=name,
            owner=b.name,
            parent=m.body(b.parentid[0]).name,
            kind=["free", "ball", "slide", "hinge"][joint.type[0]],
            point=joint.pos.tolist() if i else None,
            axis=joint.axis.tolist() if i else None,
            base=b.pos.tolist(),
            quat=b.quat.tolist(),
            bounds=joint.range.tolist() if joint.limited[0] else None,
            master="fixed"
            if fixed
            else m.joint(parent).name
            if parent is not None
            else None,
            coef=m.eq_data[k[0], :5].tolist() if k.size else None,
            feasible=domains.get(i, child.get(i)),
            internal=errors[rows].max(axis=0).tolist(),
            projected=dual[rows].max(axis=0).tolist() if not k.size else None,
        )
        if fixed and not joint.range[0] <= record["coef"][0] <= joint.range[1]:
            raise ValueError(name)
        if name.endswith(("_r", "_l")):
            other = m.joint(name[:-1] + ("l" if name.endswith("_r") else "r"))
            S = np.diag([1, 1, -1])
            sign = -1 if record["kind"] == "hinge" else 1
            record["mirror"] = [
                np.linalg.norm(joint.axis - sign * S @ other.axis),
                np.linalg.norm(joint.pos - S @ other.pos),
                np.linalg.norm(joint.range - other.range),
                np.linalg.norm(b.pos - S @ m.body(other.bodyid[0]).pos),
            ]
            ref = name[:-1] + "r"
            if ref not in branch:
                ref = ref[:-2]
            if ref in branch:
                el = branch[ref]

                def vector(e, n):
                    return np.fromstring(e.get(n, "0 0 0"), sep=" ")

                axis = vector(el, "axis")
                axis /= np.linalg.norm(axis)
                F = S if name.endswith("_l") else np.eye(3)
                record["lineage"] = [
                    np.linalg.norm(joint.axis - np.linalg.det(F) * F @ axis),
                    np.linalg.norm(joint.pos - F @ vector(el, "pos")),
                    np.linalg.norm(b.pos - F @ vector(upstream[el], "pos")),
                    np.linalg.norm(joint.range - vector(el, "range")),
                ]
        yield record


if __name__ == "__main__":
    for x in inventory(*map(Path, sys.argv[1:3])):
        print(json.dumps(x, allow_nan=False))
