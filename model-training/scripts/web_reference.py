"""Retarget unloaded editor templates into motion references only. Never reset from IK."""

import csv
import json
from pathlib import Path

import numpy as np
from rib_backward import DiscreteTrial
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from squat_stance import Screen, rates
from trc_ranges import violations

DEPTHS = (40, 60, 80, 120, 321)


def profile(c):
    f = c["frames"]
    h = np.array([x["height"] for x in f])
    drop = h[0] - h
    if not np.all(np.diff(drop) > 0) or drop[-1] < 0.321:
        raise ValueError("incomplete descent")
    marks = np.array([[x["H"][2], x["K"][2], x["pitch"]] for x in f])
    return CubicSpline(drop, marks - marks[0], extrapolate=False)


def clock(c):
    # Both pauses and changes of direction are sampled at native 100 Hz.
    u = np.r_[
        np.linspace(0, 1, c["down"] + 1),
        np.ones(c["hold"]),
        np.linspace(1, 0, c["up"] + 1)[1:],
    ]
    return u**3 * (10 - 15 * u + 6 * u * u)


def fit(s, seed, trajectory, *, native=False):
    # Preserve heel spacing and toe yaw of the existing training stance.
    # The editor uses ankle spacing, so only relative sagittal excursions transfer.
    q = s.q0 if native else seed[0]
    base, heel, rot = s.fk(q)
    joint = s.m.body("tibia_l").id
    hip = s.m.body("femur_l").id
    start = s.d.xpos[[hip, joint], 0].copy()

    def coords(q):
        return np.r_[
            q[:3] - s.q0[:3],
            (
                Rotation.from_quat(np.roll(q[3:7], -1))
                * Rotation.from_quat(np.roll(s.q0[3:7], -1)).inv()
            ).as_rotvec(),
            q[s.pos],
        ]

    x0 = coords(q)
    bounds = np.array([j.range for j in s.legs]) + np.array([0.005, -0.005])
    limits = np.vstack([np.tile([-np.inf, np.inf], (6, 1)), bounds]).T
    bottom = np.argmin(seed[:, 2])
    heights = np.array([s.fk(a)[0][2] for a in seed[: bottom + 1]])
    ref = base[2] - heights
    depths = np.linspace(0, 0.321, 33)
    nodes = [x0]
    for z in depths[1:]:
        target = trajectory(z)
        prior = coords(seed[np.argmin(abs(z - ref))])

        if native:
            prior += (x0 - coords(seed[0])) * (1 - z / 0.321)

        def errors(x, z=z, target=target, prior=prior):
            com, p, r = s.fk(s.pose(x))
            move = s.d.xpos[[hip, joint], 0] - start
            return np.r_[
                com - base + [0, 0, z],
                (p - heel).ravel(),
                0.15 * (r - rot).ravel(),
                0.008 * (move - target[:2]),
                0.0015 * (x[4] - x0[4] - target[2]),
                0.001 * (x - prior),
            ]

        res = least_squares(
            errors, np.clip(prior, *limits), bounds=limits, gtol=1e-9, max_nfev=25
        )
        nodes.append(res.x)
    return CubicSpline(depths, nodes, axis=0), base, heel, rot


def repair(s, xs, drop, base, heel, rot):
    limits = np.vstack(
        [np.tile([-np.inf, np.inf], (6, 1)), [joint.range for joint in s.legs]]
    ).T
    poses = []
    for x, z in zip(xs, drop, strict=True):
        q = s.pose(x)
        if list(violations(s.m, q)):

            def objective(y, x=x, z=z):
                com, p, r = s.fk(s.pose(y))
                return np.r_[
                    com - base + [0, 0, z],
                    (p - heel).ravel(),
                    0.15 * (r - rot).ravel(),
                    0.001 * (y - x),
                ]

            fit = least_squares(
                objective, np.clip(x, *limits), bounds=limits, gtol=1e-10, max_nfev=30
            )
            q = s.pose(fit.x)
        poses.append(q)
    return np.stack(poses)


def upright_return(s, curve, drop, base, heel, rot):
    """Refit the ascent towards native upright standing at the same foot transforms."""
    limits = np.vstack(
        [np.tile([-np.inf, np.inf], (6, 1)), [j.range for j in s.legs]]
    ).T

    def fit_node(prior):
        def loss(x):
            com, p, r = s.fk(s.pose(x))
            return np.r_[
                com[:2] - base[:2],
                (p - heel).ravel(),
                0.15 * (r - rot).ravel(),
                0.003 * (x - prior),
            ]

        return least_squares(
            loss, np.clip(prior, *limits), bounds=limits, gtol=1e-10, max_nfev=40
        ).x

    standing = fit_node(np.r_[np.zeros(6), s.q0[s.pos]])
    xs = curve(drop)
    i = len(drop) - 1 - int(drop[::-1].argmax())
    z = np.linspace(0, 1, 33)
    nodes = [
        fit_node(curve(drop[i] * u) + (1 - u) ** 2 * (standing - curve(0))) for u in z
    ]
    xs[i:] = CubicSpline(z, nodes)(drop[i:] / drop[i])
    expected = drop.copy()
    expected[i:] = base[2] - CubicSpline(z, [s.fk(s.pose(x))[0][2] for x in nodes])(
        drop[i:] / drop[i]
    )
    return repair(s, xs, expected, base, heel, rot), expected


def build(root, src, out, *, main=False, native=False, depths=None, upright=False):
    if native:
        main = True
    spec = json.loads(src.read_text())
    if (
        spec["barKg"] != 0
        or spec["schema"] != 1
        or spec["source"] != "web-symmetric-unloaded"
    ):
        raise ValueError("source")
    out.mkdir(parents=True, exist_ok=False)
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    e.reset(seed=7)
    try:
        with np.load(root / "squat/analysis.npz") as data:
            s = Screen(e, data)
        with (out / "manifest.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                [
                    "clip",
                    "frames",
                    "depth_mm",
                    "heel_error_mm",
                    "rotation_error_deg",
                    "depth_error_mm",
                    "invalid_frames",
                    "accepted",
                ]
            )
            for c in spec["clips"]:
                stance = f"{c['mm']}-{c['toe']}"
                if main and stance != "280-15":
                    continue
                target_stance = "165-0" if main else stance
                with np.load(root / f"stance5/{target_stance}.npz") as a:
                    seed = a["qpos"]
                curve, base, heel, rot = fit(s, seed, profile(c), native=native)
                if native:
                    target_stance = "native"
                for goal in depths or ((40, 60) if main else DEPTHS):
                    key = f"{target_stance}-{c['style']}-{goal}"
                    if c.get("variant"):
                        key += "-" + c["variant"]
                    drop = clock(c) * (goal / 1000)
                    q = np.stack([s.pose(x) for x in curve(drop)])
                    # Repair a spline excursion in the full IK problem. A
                    # single-coordinate interpolation would move both soles.
                    if not upright and any(list(violations(s.m, a)) for a in q):
                        q = repair(s, curve(drop), drop, base, heel, rot)
                        print(key, "refit", flush=True)
                    if upright:
                        q, drop = upright_return(s, curve, drop, base, heel, rot)
                    com, p, r = map(
                        np.array, zip(*(s.fk(row) for row in q), strict=True)
                    )
                    dx = np.linalg.norm(p - heel, axis=2).max() * 1000
                    angle = np.degrees(
                        Rotation.from_matrix(
                            (r @ rot.transpose(0, 2, 1)).reshape(-1, 3, 3)
                        ).magnitude()
                    ).max()
                    dz = max(abs(base[2] - com[:, 2] - drop)) * 1000
                    bad = sum(bool(list(violations(s.m, row))) for row in q)
                    ok = not bad and dx <= 1 and angle <= 0.5 and dz <= 1
                    w.writerow([key, len(q), goal, dx, angle, dz, bad, int(ok)])
                    if ok:
                        v, acc = rates(s.m, q, 0.01)
                        np.savez(
                            out / f"{key}.npz",
                            dt=0.01,
                            qpos=q,
                            qvel=v,
                            qacc=acc,
                            com=com,
                            goal_mm=goal,
                            web_stance=stance,
                            target_stance=target_stance,
                            provenance="synthetic-web-ik",
                            reset_allowed=False,
                            bar_kg=0,
                        )
                print(stance, c["style"], flush=True)
                f.flush()
    finally:
        e.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    for key in ("root", "src", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--main",
        action="store_true",
        help="Refit five sagittal templates to the 165-0 training reference",
    )
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument(
        "--depths", nargs="+", type=int, choices=(*DEPTHS, 200, 240, 270, 300)
    )
    build(**vars(parser.parse_args()))
