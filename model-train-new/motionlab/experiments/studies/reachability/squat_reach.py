"""Offline, bounded geometry and force checks for each subject and stance.

No result from this module is fed to the policy. Web supplies an IK seed
only. The static inverse problem is a necessary diagnostic, not a forward
simulation or a certificate of dynamic reachability.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import least_squares

from motionlab.body.anatomy import key
from motionlab.body.physics import basis, mj, read_ref
from motionlab.body.resets import load_starts
from motionlab.body.subjects import build
from motionlab.data.cohort import labels, original, training
from motionlab.data.reference import Posture, feasibility


def skew(r):
    a, b, c = r
    return np.array([[0, -c, b], [c, 0, -a], [-b, a, 0]])


def derivatives(p, y):
    """Map offline root rotation vector and coupled angles to MuJoCo tangents."""
    mat = basis(p.m, p.d)
    r = y[3:6]
    theta = np.linalg.norm(r)
    R = np.eye(3)
    if theta > 1e-8:
        w = skew(r)
        R -= (1 - np.cos(theta)) / theta**2 * w
        R += (theta - np.sin(theta)) / theta**3 * w @ w
    mat[3:6, 3:6] = p.rot0.as_matrix().T @ R
    return mat


def objective(p, y, hint, fraction, jacobian=False, *, task_only=False):
    p.set(y)
    d, m = p.d, p.m
    com, feet, height = p.measure()
    reg = np.r_[np.ones(6), [7, 5, 5], np.full(14, 1.2), np.ones(14)]
    xy = com[:2]
    # The default Web fit prefers a 19 mm COM offset and 6 mm of clearance.
    # A failed preference is not a physical impossibility. Recheck within
    # the *same* task envelope before treating the result as inconclusive.
    preferred_xy, clearance, weight = (
        (29.0, 0.5, 0.001) if task_only else (19.0, 6.0, 0.04)
    )
    if task_only:
        reg *= 0.08
    if not jacobian:
        return np.r_[
            feet.ravel() * 3,
            (d.xmat[p.feet] - p.orientation).ravel() * 180,
            xy * weight,
            xy - xy.clip(-preferred_xy, preferred_xy),
            com[2] - 402.5 * fraction,
            np.maximum(height + clearance, 0) if fraction == 1 else np.zeros(2),
            (y - hint) * reg,
        ]
    B = derivatives(p, y)
    pos, orient = [], []
    J, W = (np.empty((3, m.nv)) for _ in range(2))
    for bid in p.feet:
        mj.mj_jacBody(m, d, J, W, bid)
        pos.append(3000 * J @ B)
        R = d.xmat[bid].reshape(3, 3)
        rot = W @ B
        orient.append(
            -180 * np.stack([skew(col) @ rot for col in R.T], axis=1).reshape(9, len(y))
        )
    mj.mj_jacSubtreeCom(m, d, J, 1)
    dc = -1000 * J @ B
    hips = np.zeros((2, len(y)))
    for i, (f, k) in enumerate(zip(p.hips, p.knees, strict=True)):
        if fraction == 1 and height[i] > -clearance:
            mj.mj_jacBody(m, d, J, None, f)
            mj.mj_jacBody(m, d, W, None, k)
            hips[i] = 1000 * (J[2] - W[2]) @ B
    return np.vstack(
        [
            *pos,
            *orient,
            dc[:2] * weight,
            dc[:2] * (abs(xy) > preferred_xy)[:, None],
            dc[2],
            hips,
            np.diag(reg),
        ]
    )


def path(p, raw, guard, count=25, *, task_only=False, bounded=False):
    lo, hi = p.m.jnt_range[p.ids].T
    reserve = np.deg2rad(guard)
    lower = np.r_[np.full(6, -2.0), lo + reserve]
    upper = np.r_[np.full(6, 2.0), hi - reserve]
    # Use Web only as a change from its own standing geometry.
    ys = np.stack([p.flat(q) for q in raw])
    seed = ys[np.argmin(ys[:, 2])] - ys[0] + p.start

    def fit(hint, fraction):
        def jac(y):
            return objective(p, y, hint, fraction, True, task_only=task_only)

        return least_squares(
            lambda y: objective(p, y, hint, fraction, task_only=task_only),
            hint.clip(lower, upper),
            jac=jac,
            bounds=(lower, upper),
            max_nfev=150 if task_only else 70,
            ftol=3e-7,
            gtol=1e-6,
        ).x

    bottom = fit(seed, 1.0)
    # Densify near the endpoints, where the same change in COM can require
    # a large change in joint angles, particularly near upright extension.
    nodes = (1 - np.cos(np.linspace(0, np.pi, count))) / 2
    points = [p.start]
    for a in nodes[1:-1]:
        points.append(fit(p.start * (1 - a) + bottom * a, a))
    points.append(bottom)
    # For near-limit witnesses use shape-preserving interpolation. A cubic
    # overshoot between feasible IK nodes does not establish infeasibility.
    interpolator = PchipInterpolator if bounded else CubicSpline
    return interpolator(nodes, points)


def check(p, curve):
    m = p.m
    lo, hi = m.jnt_range[p.ids].T
    samples = curve(np.linspace(0.0, 1.0, 129))
    com, drift, heights, head, foot_z = [], [], [], [], []
    for y in samples:
        p.set(y)
        c, foot, h = p.measure()
        com.append(c)
        drift.append(np.linalg.norm(foot[:, :2], axis=-1).max())
        foot_z.append(abs(foot[:, 2]).max())
        heights.append(h)
        head.append(p.d.body("head").xpos[2])
    com = np.array(com)
    heights = np.array(heights)
    peak = com[:, 2].argmax()
    margin = np.rad2deg(np.minimum(samples[:, 6:] - lo, hi - samples[:, 6:]))
    gap = heights[peak].max()
    pos = min(head)
    leg = {}
    for label, name in (
        ("hip", "hip_flexion"),
        ("knee", "knee_angle"),
        ("ankle", "ankle_angle"),
    ):
        ix = [np.flatnonzero(p.ids == m.joint(name + "_" + s).id)[0] for s in "rl"]
        leg[label + "_deg"] = np.rad2deg(samples[peak, np.asarray(ix) + 6]).max()
        leg[label + "_reserve_deg"] = margin[:, ix].min()
    p.set(samples[peak])
    q = p.d.qpos.copy()
    v = np.zeros(m.nv)
    stat = feasibility(m, q, v, v)
    # Independent geometry, virtual inverse support, and actual muscle
    # rollout remain separate columns. No inverse forces enter simulation.
    bottom = int(
        400 <= com[peak, 2] <= 405
        and gap < 0
        and abs(com[peak, :2]).max() < 30
        and drift[peak] < 30
        and foot_z[peak] < 1
        and head[peak] >= 0.7
        and margin[peak].min() >= 0
    )
    ok = int(
        bottom
        and abs(com[:, :2]).max() < 30
        and max(drift) < 30
        and max(foot_z) < 1
        and pos >= 0.7
        and margin.min() >= 0
    )
    return dict(
        bottom=bottom,
        geometric_path=ok,
        peak_mm=com[peak, 2],
        max_hip_minus_knee_mm=gap,
        horizontal_mm=abs(com[:, :2]).max(),
        foot_xy_mm=max(drift),
        foot_z_mm=max(foot_z),
        min_head_m=pos,
        margin_deg=margin.min(),
        **leg,
        support_min_N=min(stat["foot_N"]),
        root_N=stat["root_force_N"],
        root_Nm=stat["root_moment_Nm"],
        joint_Nm=stat["joint_Nm"],
        max_activation=stat["peak_activation"],
    )


def solve(m, initial, raw):
    body = Posture(m, initial[: m.nq])
    # First retain the existing offline IK reserve. Diagnose failures with
    # the actual model ranges, never exceeding them or changing the model.
    results = []
    for reserve, nodes in ((2.0, 19), (0.5, 29), (0.0, 37)):
        result = check(body, path(body, raw, reserve, nodes))
        results.append(dict(ik_guard_deg=reserve, knots=nodes, **result))
        if result["geometric_path"]:
            break
    best = max(
        results,
        key=lambda r: (r["geometric_path"], r["bottom"], -r["max_hip_minus_knee_mm"]),
    )
    return dict(
        first_bottom=results[0]["bottom"],
        first_path=results[0]["geometric_path"],
        **best,
    )


def run(
    web,
    output,
    count,
    cache=None,
    workers=1,
    index=0,
    subjects_only=False,
    other_stances=False,
    retry=None,
    boundary=False,
):
    if boundary and not retry:
        raise ValueError("Use the boundary check only for initially inconclusive cases")
    if subjects_only and other_stances:
        raise ValueError("Choose one partition of stances")
    torch.set_num_threads(1)
    if not 0 <= index < workers:
        raise ValueError("Invalid partition")
    plan = training(labels(original()), count)
    pending = set()
    for name in retry or []:
        with name.open() as f:
            for row in csv.DictReader(f):
                if not int(row["geometric_path"]):
                    pending.add(row["case"])
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with output.open("x", buffering=1) as f:
        for i, (s, ww) in enumerate(plan):
            if i % workers != index:
                continue
            if retry and not any(key(w, s) in pending for w in ww):
                continue
            m = build(s)
            raw = read_ref(web / "web-320.npz", m)
            starts, _ = load_starts(m, web, ww, s, "cpu", torch.float64, cache)
            order = sorted(range(len(ww)), key=lambda j: abs(ww[j] - 310))
            for j in order[1:] if other_stances else order:
                if retry:
                    if key(ww[j], s) not in pending:
                        continue
                    p = Posture(m, starts[j, : m.nq].numpy())
                    curve = (
                        path(p, raw, 1e-6, 45, task_only=True, bounded=True)
                        if boundary
                        else path(p, raw, 0.5, 29, task_only=True)
                    )
                    r = check(p, curve)
                else:
                    r = solve(m, starts[j].numpy(), raw)
                row = dict(case=key(ww[j], s), **r)
                if writer is None:
                    writer = csv.DictWriter(
                        f, fieldnames=list(row), lineterminator="\n"
                    )
                    writer.writeheader()
                writer.writerow(row)
                print(
                    i,
                    row["case"],
                    r["geometric_path"],
                    round(r["peak_mm"], 2),
                    round(r["max_hip_minus_knee_mm"], 2),
                    round(r["joint_Nm"], 3),
                    flush=True,
                )
                if subjects_only:
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--subjects-only", action="store_true")
    parser.add_argument("--other-stances", action="store_true")
    parser.add_argument("--retry", nargs="+", type=Path)
    parser.add_argument("--boundary", action="store_true")
    run(**vars(parser.parse_args()))
