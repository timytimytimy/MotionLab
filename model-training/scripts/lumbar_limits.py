"""Audit converted angular limits at source coordinates. Diagnostic fixture only."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from lumbar_chart import TRUNK, chart, reference
from upper_contact import Exact, Joint, Rotation, save, wrist


def domain(folder):
    factors, motion, _ = chart(folder)
    root = ET.parse(folder / "ch9.osim")
    if root.findall(".//CoordinateLimitForce"):
        raise ValueError("check source forces")
    bounds = {}
    for n in list(factors) + list(motion):
        (node,) = root.findall(f".//Coordinate[@name='{n}']")
        if any(node.findtext(tag).strip() != "false" for tag in ("clamped", "locked")):
            raise ValueError(n)
        if n in factors:
            bounds[n] = np.fromstring(node.findtext("range"), sep=" ")
        else:
            (eq,) = root.findall(f".//CoordinateCouplerConstraint[@name='{n}_con']")
            if eq.findtext("isDisabled").strip() != "false":
                raise ValueError(n)
    return factors, motion, bounds


def convert(folder, q):
    f, _, bounds = domain(folder)
    if set(q) != set(f) or not all(
        bounds[k][0] <= x <= bounds[k][1] for k, x in q.items()
    ):
        raise ValueError("outside documented domain")
    return {k: x * f[k] for k, x in q.items()}


def models(folder):
    f, dep, _ = domain(folder)

    def fixture(probe):
        j = Joint(folder)

        def add(s):
            wrist(s)
            j.add(s)
            if probe:
                for n in list(f) + list(dep):
                    s.joint(n).limited = 0

        return Exact(folder, free_shoulders="chart", probe_hook=add)

    a, b = fixture(False), fixture(True)
    for key in (
        "jnt_range",
        "jnt_pos",
        "jnt_axis",
        "dof_armature",
        "body_mass",
        "body_inertia",
        "eq_data",
        "eq_active0",
        "actuator_gainprm",
        "actuator_biasprm",
    ):
        np.testing.assert_array_equal(getattr(a.m, key), getattr(b.m, key))
    if set(np.flatnonzero(a.m.jnt_limited != b.m.jnt_limited)) != {
        a.m.joint(n).id for n in list(f) + list(dep)
    }:
        raise ValueError("wrong intervention")
    return a, b


def limits(folder, m):
    f, dep, bounds = domain(folder)
    for n in list(f) + list(dep):
        parent, scale = (n, f[n]) if n in f else dep[n]
        j = m.joint(n)
        lo, hi = np.sort(j.range / scale)
        a, b = bounds[parent]
        yield {
            "joint": n,
            "master": parent,
            "scale": scale,
            "source_lo_deg": np.rad2deg(a),
            "source_hi_deg": np.rad2deg(b),
            "effective_lo_deg": np.rad2deg(lo),
            "effective_hi_deg": np.rad2deg(hi),
            "early_lo_deg": np.rad2deg(max(0, lo - a)),
            "early_hi_deg": np.rad2deg(max(0, b - hi)),
        }


def check(folder, models):
    f, dep, bounds = domain(folder)
    ref = reference(folder, accuracy=1e-12)
    ds = [mj.MjData(ex.m) for ex in models]
    for axis in TRUNK[:3]:
        for side, end in zip(("lo", "hi"), bounds[axis], strict=True):
            for t in range(1, 21):
                q = {n: (end * (t / 20) if n == axis else 0.0) for n in f}
                poses = ref([q[n] for n in TRUNK[:3]])
                state = convert(folder, q)
                for mode, ex, d in zip(("current", "source"), models, ds, strict=True):
                    m = ex.m
                    B = ex.forward(d, state)
                    d.qacc[:] = 0
                    mj.mj_inverse(m, d)
                    sac = d.body("sacrum")
                    R = sac.xmat.reshape(3, 3).T
                    err = []
                    for i, (p, U) in enumerate(poses):
                        l = d.body("lumbar" + str(5 - i))
                        err.append(
                            (
                                1000 * np.linalg.norm(R @ (l.xpos - sac.xpos) - p),
                                np.rad2deg(
                                    Rotation.from_matrix(
                                        U.T @ R @ l.xmat.reshape(3, 3)
                                    ).magnitude()
                                ),
                            )
                        )
                    pos, rot = np.max(err, axis=0)
                    ids = np.flatnonzero(
                        d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_JOINT
                    )
                    forces = np.zeros(d.nefc)
                    active = []
                    for i in ids:
                        name = m.joint(d.efc_id[i]).name
                        if name in f or name in dep:
                            forces[i] = d.efc_force[i]
                            active.append(name)
                    v = np.zeros(m.nv)
                    mj.mj_mulJacTVec(m, d, v, forces)
                    torque = v @ B[:, ex.names.index(axis)] * f[axis]
                    yield {
                        "mode": mode,
                        "axis": axis,
                        "side": side,
                        "step": t,
                        "source_deg": np.rad2deg(q[axis]),
                        "active": "|".join(active),
                        "limits": len(active),
                        "source_Nm": torque,
                        "max_pos_mm": pos,
                        "max_rot_deg": rot,
                    }
                np.testing.assert_array_equal(ds[0].qpos, ds[1].qpos)


if __name__ == "__main__":
    folder, out = map(Path, sys.argv[1:])
    pair = models(folder)
    save(out, "limits", list(limits(folder, pair[0].m)))
    save(out, "reactions", list(check(folder, pair)))
