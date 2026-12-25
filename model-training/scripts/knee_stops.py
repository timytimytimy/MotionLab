"""Separate physical knee stops from transforms. Candidate-only; retain all master bounds."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import digest
from exact_joints import Exact
from native_contact import tangent, wrist
from native_report import save
from passive_audit import RAJ


def schema(folder):
    path = folder / "raj.osim"
    if digest(path) != RAJ:
        raise ValueError("unrecognized knee source")
    root = ET.parse(path)
    for side in "rl":
        master = "knee_angle_" + side
        beta = master + "_beta"
        c = root.find(
            f".//CoordinateCouplerConstraint[@name='patellofemoral_knee_angle_{side}_con']"
        )
        if (
            c.findtext("dependent_coordinate_name") != beta
            or c.findtext("independent_coordinate_names") != master
            or c.findtext("isEnforced", "true") != "true"
        ):
            raise ValueError("patella")
        np.testing.assert_array_equal(
            np.fromstring(c.findtext(".//coefficients"), sep=" "), [1, 0]
        )
        for name, coord, prefix in [
            ("walker_knee", master, "knee_angle_"),
            ("patellofemoral", beta, "knee_angle_beta_"),
        ]:
            joint = root.find(f".//CustomJoint[@name='{name}_{side}']")
            (k,) = joint.findall(".//Coordinate")
            if k.get("name") != coord or (k.findtext("clamped") == "true") != (
                coord == master
            ):
                raise ValueError(coord)
            for a in joint.findall(".//TransformAxis"):
                if not a.findtext("coordinates") or (
                    coord == master and a.get("name") == "rotation1"
                ):
                    continue
                if a.findtext("coordinates") != coord:
                    raise ValueError(a.get("name"))
                yield (
                    prefix + a.get("name") + "_" + side,
                    master,
                    np.fromstring(a.findtext(".//y"), sep=" "),
                    np.fromstring(
                        root.find(f".//Coordinate[@name='{master}']").findtext("range"),
                        sep=" ",
                    ),
                )


def source_stops(spec, folder):
    rows = list(schema(folder))
    if len(rows) != 14:
        raise ValueError("axes")
    for child, parent, _, bounds in rows:
        (eq,) = [e for e in spec.equalities if e.name1 == child]
        if eq.name2 != parent or not eq.active or not spec.joint(parent).limited:
            raise ValueError(child)
        np.testing.assert_allclose(spec.joint(parent).range, bounds, atol=1e-8)
        spec.joint(child).limited = 0


def pair(folder):
    def edit(s):
        wrist(s)
        source_stops(s, folder)

    a = Exact(folder, probe_hook=wrist)
    b = Exact(folder, probe_hook=edit)
    m, u = a.m, b.m
    for name in [
        "jnt_range",
        "jnt_axis",
        "jnt_pos",
        "eq_data",
        "eq_active0",
        "eq_obj1id",
        "eq_obj2id",
        "dof_armature",
        "body_mass",
        "body_inertia",
        "actuator_gainprm",
    ]:
        np.testing.assert_array_equal(getattr(m, name), getattr(u, name))
    if set(np.flatnonzero(m.jnt_limited != u.jnt_limited)) != {
        m.joint(n).id for n, *_ in schema(folder)
    }:
        raise ValueError("scope")
    return a, b


def assess(ex, angle):
    m = ex.m
    d = mj.MjData(m)
    P = ex.forward(d, {"knee_angle_" + s: np.deg2rad(angle) for s in "rl"})
    err = tangent(ex, d)
    if max(err) > 1e-10:
        raise ValueError("projection")
    d.qacc[:] = 0
    mj.mj_inverse(m, d)
    ids = np.flatnonzero(d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT)
    result = []
    for i in ids:
        name = m.joint(d.efc_id[i]).name
        if not name.startswith("knee_angle"):
            continue
        master = "knee_angle_" + name[-1]
        f = np.zeros(d.nefc)
        f[i] = d.efc_force[i]
        v = np.empty(m.nv)
        mj.mj_mulJacTVec(m, d, v, f)
        result.append(
            dict(
                angle_deg=angle,
                joint=name,
                master=int(name == master),
                violation=-d.efc_pos[i],
                reaction=d.efc_force[i],
                projected_Nm=v @ P[:, ex.names.index(master)],
            )
        )
    return result, d


def compare(a, b, grid):
    for angle in grid:
        base, d = assess(a, angle)
        trial, e = assess(b, angle)
        for k in ("qpos", "xpos", "xmat", "actuator_length", "actuator_moment"):
            np.testing.assert_array_equal(getattr(d, k), getattr(e, k))
        if trial != [r for r in base if r["master"]]:
            raise ValueError(trial)
        for row in base:
            yield dict(**row, retained=int(row["master"]))


if __name__ == "__main__":
    folder, dst = map(Path, sys.argv[1:3])
    dst.mkdir(exist_ok=True)
    a, b = pair(folder)
    save(
        dst, "inverse", list(compare(a, b, np.r_[-1, np.arange(0, 120.01, 0.25), 121]))
    )
    from source_envelope import install

    names = {n: y for n, _, y, _ in schema(folder)}
    rows = install(a)
    install(b)
    save(
        dst,
        "ranges",
        [
            dict(
                name=r["name"],
                knot_min=min(names[r["name"]]),
                knot_max=max(names[r["name"]]),
                old_lo=r["old"][0],
                old_hi=r["old"][1],
                curve_min=r["image"][0],
                curve_max=r["image"][1],
                old_peak=r["old_peak"],
            )
            for r in rows
            if r["name"] in names
        ],
    )
    save(
        dst, "envelope", list(compare(a, b, np.r_[-1, np.arange(0, 120.01, 0.25), 121]))
    )
