"""Bilateral bar clearance on the same 428-channel body. No added support."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from grip_audit import duplicates
from native_report import save
from scipy.spatial.transform import Rotation
from trc_equipment import Shaft
from trc_ranges import violations
from trc_rig import FRAMES, Rig
from upper_contact import AC, SC, Exact, extent
from upper_reach import JOINTS, endpoints


def hand(m, i):
    b = m.body(m.geom_bodyid[i])
    while b.id:
        if b.name.startswith("lunate_"):
            return b.name[-1]
        b = m.body(b.parentid[0])
    return ""


def radial(m, d, g, center, R):
    from scipy.optimize import brentq

    delta = (d.geom_xpos[g] - center) @ R
    a = R.T @ d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    if abs(delta[2]) + sum(sz) >= 1.1:
        raise ValueError("end cap")
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
        v = a[:2, 2]
        t = np.clip(-delta[:2] @ v / max(v @ v, 1e-20), -sz[1], sz[1])
        gap = np.linalg.norm(delta[:2] + t * v) - sz[0]
    elif m.geom_type[g] == mj.mjtGeom.mjGEOM_ELLIPSOID:
        M = a[:2] * sz
        w, Q = np.linalg.eigh(M @ M.T)
        xy = Q.T @ delta[:2]

        def test(t):
            return sum(w * (xy / (w + t)) ** 2) - 1

        if test(0) <= 0:
            return -14.5
        lam = brentq(test, 0.0, 1.0, xtol=1e-15)
        gap = np.linalg.norm(xy * lam / (w + lam))
    else:
        raise ValueError("shape")
    return 1000 * (gap - 0.0145)


def scan(r, folder, records, observer=None):
    m, d = r.m, r.d
    link = Exact(r.folder)
    src = mj.MjData(link.m)
    valid = set(np.flatnonzero(m.geom_contype)) - set(duplicates(m))
    sides = {s: sorted(i for i in valid if hand(m, i) == s) for s in "rl"}
    pads = [i for i in valid if m.body(m.geom_bodyid[i]).name in ("torso", "thorax")]

    def gap(a, b):
        return 1000 * mj.mj_geomDistance(m, d, a, b, 0.3, None)

    for i, f in enumerate(FRAMES, 1):
        r.read(f)
        with np.load(folder / f"dev01_{i}.npz") as z:
            if z["allow_training"] or z["frames"].tolist() != [f]:
                raise ValueError("identity")
            initial = z["qpos"][0]
        r.forward(initial)
        cross = min(gap(a, b) for a in sides["r"] for b in sides["l"])
        for deg in (0, 30, 60, 90):
            link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
            for level in (2, 4):
                rows = [
                    x
                    for x in records
                    if int(x["chart_deg"]) == deg and int(x["level"]) == level
                ]
                if [x["side"] for x in rows] != ["r", "l"] or len(
                    {x["shift_mm"] for x in rows}
                ) != 1:
                    raise ValueError("grid")
                pose = {n: initial[k] for n, k in r.idx.items()}
                pose.update(
                    {
                        k + "_" + s: src.joint(k + "_" + s).qpos[0]
                        for s in "rl"
                        for k in SC + AC
                    }
                )
                pose.update(
                    {
                        j + "_" + x["side"]: np.deg2rad(float(x[j]))
                        for x in rows
                        for j in JOINTS
                    }
                )
                for n in pose:
                    if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                        pose[n] = 0.6
                    if n.startswith("cmc_flexion"):
                        pose[n] = 0.7
                r.ex.forward(d, pose)
                base = d.body("torso").xpos
                R = d.body("torso").xmat.reshape(3, 3)
                height = ((d.geom(f"torso_geom_{13 - level}").xpos - base) @ R)[1]
                back = max(extent(m, d, g, base, R, height, -1, False)[0] for g in pads)
                center = base + R @ np.array(
                    [-back - float(rows[0]["shift_mm"]) / 1000, height, 0.0]
                )
                d.qpos[-7:] = np.r_[
                    center, np.roll(Rotation.from_matrix(R).as_quat(), 1)
                ]
                mj.mj_forward(m, d)
                reach = max(
                    1000
                    * np.linalg.norm(
                        (endpoints(d, s) - center) @ R
                        - np.array([[0, 0, sign * 0.48], [0, 0, sign * 0.30]]),
                        axis=1,
                    ).max()
                    for s, sign in [("r", 1), ("l", -1)]
                )
                right, left = [
                    min(radial(m, d, a, center, R) for a in sides[s]) for s in "rl"
                ]
                torso = min(radial(m, d, g, center, R) for g in pads)
                axes = " ".join(x[0] for x in violations(m, d.qpos))
                if observer and reach < 0.001 and not axes:
                    observer(r, f, deg, level, center.copy(), R.copy(), sides)
                yield {
                    "frame": f,
                    "chart": deg,
                    "level": level,
                    "old_fit": min(int(x["success"]) for x in rows),
                    "initial_cross_mm": cross,
                    "endpoint_error_mm": reach,
                    "right_mm": right,
                    "left_mm": left,
                    "thorax_mm": torso,
                    "outside": axes,
                    "endpoint_and_pad_clearance": min(torso, right, left) >= 0
                    and not axes
                    and reach < 0.001,
                }


if __name__ == "__main__":
    folder, lib, source, path, poses, dest = map(Path, sys.argv[1:])
    with poses.open() as fp:
        records = list(csv.DictReader(fp))
    save(
        dest,
        "grasp",
        list(
            scan(
                Rig(folder, lib, source, thumb=True, equipment=Shaft(20)), path, records
            )
        ),
    )
