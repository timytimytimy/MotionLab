"""Retarget a Web bodyweight squat to stock 354-channel motion clips, without muscle labels."""

import argparse
import json
from pathlib import Path

import numpy as np
from body_cpu import independent, mj, project
from kit_squat import model
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

DEPTHS = (160, 200, 250, 300, 350, 400)
FEET = ("calcn_r", "calcn_l", "toes_r", "toes_l")


def source_layout(source, m):
    from high_knee import model_id
    from rib_backward import DiscreteTrial

    if str(source["provenance"]) != "synthetic-web-ik" or source["reset_allowed"]:
        raise ValueError("expected read-only Web IK, not rollout states")
    if (
        str(source["knee_model"]) != model_id()
        or float(source["bar_kg"]) != 0
        or not np.isclose(source["dt"], 0.01)
    ):
        raise ValueError("expected bodyweight 100 Hz Web input")
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    try:
        e.enable_contact()
        e.reset(seed=7)
        d = mj.MjData(e.m)
        d.qpos[:] = source["qpos"][0]
        mj.mj_forward(e.m, d)
        ids = [e.m.joint(m.joint(j).name).qposadr[0] for j in independent(m)]
        anchors = np.stack([d.body(n).xpos for n in FEET])
        anchors[:, 2] = 0.02
        return ids, anchors, np.stack([d.body(n).xmat for n in FEET])
    finally:
        e.close()


def fit(source, m):
    q = source["qpos"]
    drops = 1000 * (source["com"][0, 2] - source["com"][:, 2])
    if float(source["goal_mm"]) != 400 or abs(drops.max() - 400) > 1:
        raise ValueError("inadequate Web range")
    ids, feet, rot = source_layout(source, m)
    idx = independent(m)
    adr = m.jnt_qposadr[idx]
    bids = [m.body(n).id for n in FEET]
    d = mj.MjData(m)
    d.qpos[:7] = q[0, :7]
    d.qpos[adr] = q[0, ids]
    project(m, d)
    root = Rotation.from_quat(q[0, [4, 5, 6, 3]])
    lo, hi = m.jnt_range[idx].T
    bounds = np.r_[[-2] * 6, lo], np.r_[[2] * 6, hi]
    a, b = m.eq_obj1id, m.eq_obj2id
    dest = m.jnt_qposadr[a]
    src = m.jnt_qposadr[b]

    def setpose(x):
        d.qpos[:3] = x[:3]
        d.qpos[3:7] = (Rotation.from_rotvec(x[3:6]) * root).as_quat()[[3, 0, 1, 2]]
        d.qpos[adr] = x[6:]
        v = np.where(b >= 0, (d.qpos - m.qpos0)[src], 0.0)
        d.qpos[dest] = m.qpos0[dest] + (
            m.eq_data[:, :5] * v[:, None] ** np.arange(5)
        ).sum(1)
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)

    pairs = list(zip(m.pair_geom1, m.pair_geom2, strict=True))

    def solve(mm, center, seed=None):
        frame = q[np.argmin(abs(drops[: drops.argmax() + 1] - mm))]
        prior = np.r_[
            frame[:3],
            (Rotation.from_quat(frame[[4, 5, 6, 3]]) * root.inv()).as_rotvec(),
            frame[ids],
        ]
        target = center - [0.0, 0.0, mm / 1000]

        def objective(x):
            setpose(x)
            separation = []
            if mm >= 320:
                mj.mj_fwdPosition(m, d)
                separation = [
                    3000
                    * min(0.0, mj.mj_geomDistance(m, d, g1, g2, 0.006, None) - 0.004)
                    for g1, g2 in pairs
                ]
            return np.r_[
                separation,
                5000 * (d.xpos[bids] - feet).ravel(),
                250 * (d.xmat[bids] - rot).ravel(),
                np.array([350, 350, 1900]) * (d.subtree_com[1] - target),
                2 * (x[3:6] - prior[3:6]),
                20 * (x[6:9] - prior[6:9]),
                (x[9:] - prior[9:]),
            ]

        result = least_squares(
            objective,
            prior.clip(*bounds) if seed is None else seed,
            bounds=bounds,
            max_nfev=80,
        )
        setpose(result.x)
        return result.x

    solve(0, d.subtree_com[1].copy())
    center = d.subtree_com[1].copy()
    grid = np.r_[np.arange(0, 350, 10), np.arange(350, 401, 5)]
    poses = []
    for mm in grid:
        poses.append(solve(mm, center, poses[-1] if poses else None))
    curve = PchipInterpolator(grid, poses)
    phase = (drops / drops.max()).clip(0, 1)
    phase[[0, -1]] = 0.0
    for goal in DEPTHS:
        poses = []
        for x in curve(phase * goal):
            setpose(x)
            poses.append(d.qpos.copy())
        yield goal, np.array(poses)


def audit(m, q):
    d = mj.MjData(m)
    ids = independent(m)
    limited = np.flatnonzero(m.jnt_limited)
    foot_ids = [m.body(n).id for n in FEET]
    zs = []
    xy = []
    f = []
    depth = []
    over = []
    floor = m.geom("floor").id
    for pose in q:
        d.qpos[:] = pose
        mj.mj_forward(m, d)
        zs.append(d.subtree_com[1, 2])
        xy.append(d.subtree_com[1, :2].copy())
        f.append(d.xpos[foot_ids].copy())
        depth.append(
            -1000 * min([c.dist for c in d.contact if floor not in c.geom] + [0.0])
        )
        v = pose[m.jnt_qposadr]
        lo, hi = m.jnt_range.T
        over.append(np.maximum(0, np.maximum(v - hi, lo - v)))
    exc = np.max(over, axis=0)
    coupled = np.setdiff1d(limited, ids)
    slide = coupled[m.jnt_type[coupled] == mj.mjtJoint.mjJNT_SLIDE]
    hinge = coupled[m.jnt_type[coupled] == mj.mjtJoint.mjJNT_HINGE]
    return {
        "drop_mm": float(1000 * (zs[0] - min(zs))),
        "foot_mm": float(np.linalg.norm(np.array(f) - f[0], axis=2).max() * 1000),
        "com_xy_mm": float(np.linalg.norm(np.array(xy) - xy[0], axis=1).max() * 1000),
        "self_overlap_mm": float(max(depth)),
        "independent_deg": float(np.rad2deg(exc[ids].max())),
        "coupled_mm": float(1000 * exc[slide].max()),
        "coupled_deg": float(np.rad2deg(exc[hinge].max())),
    }


def generate(source, out):
    out.mkdir(exist_ok=False)
    m = model()
    checks = {}
    for goal, q in fit(source, m):
        r = audit(m, q)
        print(goal, r, flush=True)
        checks[goal] = r
        if (
            not np.isfinite(q).all()
            or abs(r["drop_mm"] - goal) > 1
            or r["foot_mm"] > 5
            or r["self_overlap_mm"] > 1e-6
            or r["independent_deg"] > 1e-5
        ):
            raise ValueError(f"IK {goal}")
        period = np.vstack([q[:-1], np.repeat(q[:1], 55, axis=0)])
        np.savez(
            out / f"squat-{goal}.npz",
            qpos=np.vstack([np.tile(period, (3, 1)), period[0]]),
            frequency=100.0,
            jnt_type=m.jnt_type,
            joint_names=[m.joint(i).name for i in range(m.njnt)],
            period=len(period),
            depth_mm=goal,
        )
    (out / "checks.json").write_text(json.dumps(checks, indent=2))
    (out / "train.txt").write_text("".join(f"squat-{goal}.npz\n" for goal in DEPTHS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    with np.load(args.source, allow_pickle=False) as z:
        generate(z, args.out)
