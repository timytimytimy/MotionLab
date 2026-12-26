"""Retarget unloaded editor templates into motion references only. Never reset from IK."""

import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_backward import DiscreteTrial
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from squat_stance import Screen, rates
from trc_ranges import violations

DEPTHS = (40, 60, 80, 120, 321)


class WebScreen(Screen):
    """Include sagittal lumbar freedom in IK, with the host's active coupling."""

    def enable_trunk(self):
        lumbar = self.m.joint("flex_extension")
        self.legs.append(lumbar)
        self.pos.append(lumbar.qposadr[0])
        self.vel.append(lumbar.dofadr[0])
        rows = np.flatnonzero(
            self.m.eq_active0
            & (self.m.eq_obj2id == lumbar.id)
            & (self.m.eq_type == mj.mjtEq.mjEQ_JOINT)
        )
        if len(rows) != 5 or np.any(self.m.eq_data[rows][:, [0, 2, 3, 4]]):
            raise ValueError("expected five linear lumbar links")
        children = self.m.eq_obj1id[rows]
        names = [self.m.joint(j).name for j in children]
        if set(names) != {"Abs_r3", "L4_L5_FE", "L3_L4_FE", "L2_L3_FE", "L1_L2_FE"}:
            raise ValueError("unexpected lumbar coupling")
        self.children = children
        self.spine = (
            self.m.jnt_qposadr[children],
            self.m.eq_data[rows, 1],
            lumbar.qposadr[0],
        )
        if np.any(self.m.qpos0[self.spine[0]]) or self.m.qpos0[self.spine[2]]:
            raise ValueError("nonzero lumbar reference")
        self.spine_gain = 1 + sum(
            g
            for name, g in zip(names, self.spine[1], strict=True)
            if name.endswith("_FE")
        )

    def bounds(self):
        from trc_domain import preimage

        limits = np.array([j.range for j in self.legs])
        if hasattr(self, "spine"):
            for i, gain in zip(self.children, self.spine[1], strict=True):
                j = self.m.joint(i)
                limits[-1] = preimage(limits[-1], j.range, gain, 0.0)
        return limits

    def pose(self, x):
        q = super().pose(x)
        if hasattr(self, "spine"):
            indices, coeff, parent = self.spine
            q[indices] = coeff * q[parent]
        return q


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


def fit(s, seed, trajectory, *, native=False, maximum=0.321, smooth=False):
    # Preserve heel spacing and toe yaw of the existing training stance.
    # The editor uses ankle spacing, so only relative sagittal excursions transfer.
    q = s.q0 if native else seed[0]
    base, heel, rot = s.fk(q)
    joint = s.m.body("tibia_l").id
    hip = s.m.body("femur_l").id
    start = s.d.xpos[[hip, joint], 0].copy()
    trunk = hasattr(s, "spine")
    if trunk:
        upper = s.m.body("humerus_l").id

        def lean():
            arm = s.d.xpos[upper] - s.d.xpos[hip]
            return np.arctan2(arm[0], arm[2])

        initial_lean = lean()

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
    bounds = s.bounds() + np.array([0.005, -0.005])
    limits = np.vstack([np.tile([-np.inf, np.inf], (6, 1)), bounds]).T
    bottom = np.argmin(seed[:, 2])
    heights = np.array([s.fk(a)[0][2] for a in seed[: bottom + 1]])
    ref = base[2] - heights
    if maximum > trajectory.x[-1]:
        raise ValueError("requested depth exceeds Web data")
    depths = np.linspace(0, maximum, max(33, 1 + round(100 * maximum)))
    nodes = [x0]
    for z in depths[1:]:
        target = trajectory(z)
        prior = coords(seed[np.argmin(abs(z - ref))])
        if maximum > 0.321 and z > ref.max():
            prior = nodes[-1].copy()

        if native:
            prior += (x0 - coords(seed[0])) * (1 - z / maximum)

        def errors(x, z=z, target=target, prior=prior):
            com, p, r = s.fk(s.pose(x))
            move = s.d.xpos[[hip, joint], 0] - start
            pitch = lean() - initial_lean if trunk else x[4] - x0[4]
            delta = x - prior
            if trunk:
                # Penalize the full chain motion rather than the small master alone.
                delta[-1] = (x[-1] - x0[-1]) * s.spine_gain
            return np.r_[
                com - base + [0, 0, z],
                (p - heel).ravel(),
                0.15 * (r - rot).ravel(),
                0.008 * (move - target[:2]),
                0.0015 * (pitch - target[2]),
                0.001 * delta,
            ]

        res = least_squares(
            errors,
            np.clip(nodes[-1] if maximum > 0.321 else prior, *limits),
            bounds=limits,
            gtol=1e-9,
            max_nfev=60 if maximum > 0.321 else 25,
        )
        nodes.append(res.x)
    if smooth:
        # Spread local changes of direction over adjacent knots, then refit
        # the feet and COM. This operates on IK references only.
        from scipy.ndimage import gaussian_filter1d

        values = np.asarray(nodes)
        padded = np.pad(
            values,
            ((len(values) - 1, len(values) - 1), (0, 0)),
            mode="reflect",
            reflect_type="odd",
        )
        priors = gaussian_filter1d(padded, len(values) / 8, axis=0)[
            len(values) - 1 : 2 * len(values) - 1
        ]
        for i in range(1, len(nodes) - 1):

            def project(x, i=i):
                com, p, r = s.fk(s.pose(x))
                delta = x - priors[i]
                if trunk:
                    delta[-1] *= s.spine_gain
                return np.r_[
                    com - base + [0, 0, depths[i]],
                    (p - heel).ravel(),
                    0.15 * (r - rot).ravel(),
                    0.004 * delta,
                ]

            nodes[i] = least_squares(
                project, nodes[i], bounds=limits, gtol=1e-10, max_nfev=40
            ).x
    return CubicSpline(depths, nodes, axis=0), base, heel, rot


def repair(s, xs, drop, base, heel, rot):
    limits = np.vstack([np.tile([-np.inf, np.inf], (6, 1)), s.bounds()]).T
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
    limits = np.vstack([np.tile([-np.inf, np.inf], (6, 1)), s.bounds()]).T

    def fit_node(prior, standing=False):
        def loss(x):
            candidate = np.r_[x, prior[-1]] if standing else x
            com, p, r = s.fk(s.pose(candidate))
            delta = candidate - prior
            if hasattr(s, "spine"):
                delta[-1] *= s.spine_gain
            return np.r_[
                com[:2] - base[:2],
                (p - heel).ravel(),
                0.15 * (r - rot).ravel(),
                0.003 * delta,
            ]

        bounds = limits[:, :-1] if standing else limits
        initial = prior[:-1] if standing else prior
        solution = least_squares(
            loss, np.clip(initial, *bounds), bounds=bounds, gtol=1e-10, max_nfev=40
        ).x
        return np.r_[solution, prior[-1]] if standing else solution

    standing = fit_node(np.r_[np.zeros(6), s.q0[s.pos]], standing=hasattr(s, "spine"))
    xs = curve(drop)
    i = len(drop) - 1 - int(drop[::-1].argmax())
    z = np.linspace(0, 1, 33)
    nodes = [
        fit_node(
            curve(drop[i] * u) + (1 - u) ** 2 * (standing - curve(0)),
            standing=bool(u == 0 and hasattr(s, "spine")),
        )
        for u in z
    ]
    xs[i:] = CubicSpline(z, nodes)(drop[i:] / drop[i])
    expected = drop.copy()
    expected[i:] = base[2] - CubicSpline(z, [s.fk(s.pose(x))[0][2] for x in nodes])(
        drop[i:] / drop[i]
    )
    return repair(s, xs, expected, base, heel, rot), expected


def build(
    root,
    src,
    out,
    *,
    main=False,
    native=False,
    depths=None,
    upright=False,
    trunk=False,
    smooth=False,
):
    if depths is not None and (not depths or min(depths) <= 0):
        raise ValueError("positive depths required")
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
            s = WebScreen(e, data)
        if trunk:
            s.enable_trunk()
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
                goals = depths or ((40, 60) if main else DEPTHS)
                curve, base, heel, rot = fit(
                    s,
                    seed,
                    profile(c),
                    native=native,
                    maximum=max(321, max(goals)) / 1000,
                    smooth=smooth,
                )
                if native:
                    target_stance = "native"
                for goal in goals:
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
                    if trunk:
                        children, gain, parent = s.spine
                        np.testing.assert_allclose(
                            q[:, children],
                            q[:, parent, None] * gain,
                            atol=1e-12,
                            rtol=0,
                        )
                        np.testing.assert_allclose(
                            q[-1, parent], s.q0[parent], atol=1e-10, rtol=0
                        )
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
                            trunk=trunk,
                            smooth=smooth,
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
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--trunk", action="store_true")
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--depths", nargs="+", type=int)
    build(**vars(parser.parse_args()))
