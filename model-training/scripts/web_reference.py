"""Retarget unloaded editor templates into motion references only. Never reset from IK."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np
from high_knee import model_id
from rib_backward import DiscreteTrial
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from squat_stance import Screen, rates
from trc_ranges import violations

DEPTHS = (40, 60, 80, 120, 321)


class WebScreen(Screen):
    """Include sagittal lumbar freedom in IK, with the host's active coupling."""

    def allow_balance(self):
        self.mobile = True
        self.arm_links = []
        for side in "rl":
            for name in ("elbow_flex", "elv_angle", "shoulder_elv"):
                j = self.m.joint(name + "_" + side)
                self.legs.append(j)
                self.pos.append(j.qposadr[0])
                self.vel.append(j.dofadr[0])
                for r in np.flatnonzero(
                    (self.m.eq_obj2id == j.id)
                    & self.m.eq_active0
                    & (self.m.eq_type == mj.mjtEq.mjEQ_JOINT)
                ):
                    if np.any(self.m.eq_data[r, [0, 2, 3, 4]]):
                        raise ValueError("arm coupling")
                    child = self.m.jnt_qposadr[self.m.eq_obj1id[r]]
                    self.arm_links.append((child, j.qposadr[0], self.m.eq_data[r, 1]))
        self.arm_links = tuple(self.arm_links)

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

    def bounds(self, *, coupled_arms=False):
        from trc_domain import preimage

        limits = np.array([j.range for j in self.legs])
        if coupled_arms:
            # A legal master angle can still violate a dependent coordinate.
            # Intersect all child domains during the offline whole-pose refit.
            for child, parent, gain in getattr(self, "arm_links", ()):
                (joint_id,) = np.flatnonzero(self.m.jnt_qposadr == child)
                j = self.m.joint(int(joint_id))
                if j.limited[0]:
                    slot = self.pos.index(parent)
                    limits[slot] = preimage(limits[slot], j.range, gain, 0.0)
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
        for i, j, gain in getattr(self, "arm_links", ()):
            q[i] = q[j] * gain
        return q


def profile(c):
    f = c["frames"]
    h = np.array([x["height"] for x in f])
    drop = h[0] - h
    if not np.all(np.diff(drop) > 0) or drop[-1] < 0.321:
        raise ValueError("incomplete descent")
    marks = np.array([[x["H"][2], x["K"][2], x["pitch"]] for x in f])
    if "subject" in c:
        lateral = np.radians([x["lateralDeg"] for x in f])
        marks = np.column_stack([marks, lateral])
    return CubicSpline(drop, marks - marks[0], extrapolate=False)


def reference_options(c, goals):
    """Separate IK continuation from requested output depths and hip guidance."""
    required = max(321, max(goals))
    horizon = c.get("fit_depth_mm", required)
    if not isinstance(horizon, int) or horizon < required:
        raise ValueError("fit_depth_mm must cover all requested depths and 321 mm")
    prior = c.get("hip_prior")
    mode = c.get("hip_guidance", "both" if prior is not None else "free")
    if mode not in ("both", "free", "lateral", "rotation"):
        raise ValueError("unknown hip guidance")
    if mode in ("lateral", "rotation") and "subject" not in c:
        raise ValueError("split hip guidance requires a personalized Web clip")
    if mode in ("both", "rotation") and prior is None:
        raise ValueError("missing hip_prior for rotation")
    return horizon, mode


def clock(c):
    # Both pauses and changes of direction are sampled at native 100 Hz.
    u = np.r_[
        np.linspace(0, 1, c["down"] + 1),
        np.ones(c["hold"]),
        np.linspace(1, 0, c["up"] + 1)[1:],
    ]
    return u**3 * (10 - 15 * u + 6 * u * u)


def com_weights(s, standing=False):
    free = (
        getattr(s, "mobile", False)
        and not getattr(s, "centered", False)
        and not standing
    )
    if free and getattr(s, "free_shift", False):
        return [0.004, 1.0, 1.0]
    return [0.04 if free else 1.0, 1.0, 1.0]


def fit(s, seed, trajectory, *, native=False, maximum=0.321, smooth=False):
    # Preserve heel spacing and toe yaw of the existing training stance.
    # The editor uses ankle spacing, so only relative sagittal excursions transfer.
    q = s.q0 if native else seed[0]
    from high_knee import stance

    if not native and model_id() != "legacy":
        q = stance(s.m, s.e.session.cache["reset"][1].curves, q)
    s.free_shift = False
    base, heel, rot = s.fk(q)
    joint = s.m.body("tibia_l").id
    hip = s.m.body("femur_l").id
    start = s.d.xpos[[hip, joint], 0].copy()
    if getattr(s, "personalized", False):
        lateral_pairs = np.array(
            [[s.m.body(k + "_" + side).id for k in ("femur", "tibia")] for side in "rl"]
        )
        lateral_sign = np.sign(
            s.d.xpos[lateral_pairs[:, 0], 1] - s.d.xpos[lateral_pairs[:, 0], 1].mean()
        )
        vec = s.d.xpos[lateral_pairs[:, 1]] - s.d.xpos[lateral_pairs[:, 0]]
        lateral_start = np.arcsin(
            np.clip(vec[:, 1] * lateral_sign / np.linalg.norm(vec, axis=1), -1, 1)
        )
    pelvis = getattr(s, "pelvis", False)
    legacy = getattr(s, "legacy_hip_prior", False)
    guidance = getattr(
        s,
        "hip_guidance",
        "both" if getattr(s, "hip_prior", None) is not None else "free",
    )
    if pelvis:
        femurs = [s.m.body("femur_" + side).id for side in "rl"]
        shins = [s.m.body("tibia_" + side).id for side in "rl"]

        def gap():
            return s.d.xpos[femurs, 2] - s.d.xpos[shins, 2]

        standing_gap = gap()
    mobile = getattr(s, "mobile", False)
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
    gravity = getattr(s, "gravity", False)
    if gravity:
        junction = s.m.joint("T12_L1_FE")
        torso = junction.bodyid[0]

        def lever():
            return s.d.subtree_com[torso, 0] - s.d.xanchor[junction.id, 0]

        rest = lever()
    reach = getattr(s, "reach", False)
    if reach:
        wrists = [s.m.body("capitate_" + side).id for side in "rl"]
        shoulders = [s.m.body("humerus_" + side).id for side in "rl"]

        def span():
            return s.d.xpos[wrists] - s.d.xpos[shoulders]

        initial = span()
        arm = np.linalg.norm(initial, axis=1)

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
            if mobile:
                delta[-7:-1] = 0.4 * (x[-7:-1] - x0[-7:-1])
                delta[-1] *= 3
                # Smooth cost for spending all joint travel early in a deep descent.
                # Reference IK only. Every active limit is still the source limit.
                excursion = (x[6:18] - x0[6:18]) / (limits[1, 6:18] - limits[0, 6:18])
                # No preferential cost for using available hip flexion or yaw.
                extra = 0.004 * excursion**3
                if guidance != "free":
                    # The femur direction does not determine axial rotation.
                    # A zero target still penalizes rotation away from standing.
                    if len(target) == 4 and guidance != "rotation":
                        # Web measures the inclination of the actual femur, not a
                        # prescribed hip joint angle. Match its change in 3D.
                        vec = (
                            s.d.xpos[lateral_pairs[:, 1]]
                            - s.d.xpos[lateral_pairs[:, 0]]
                        )
                        lateral = np.arcsin(
                            np.clip(
                                vec[:, 1] * lateral_sign / np.linalg.norm(vec, axis=1),
                                -1,
                                1,
                            )
                        )
                        extra = np.r_[
                            extra, 0.012 * (lateral - lateral_start - target[3])
                        ]
                    if guidance != "lateral":
                        abd, rotation = np.radians(s.hip_prior)
                        target_hip = np.tile([-abd, rotation], 2) * (z / maximum)
                        idx = [7, 8, 13, 14]
                        change = x[idx] - x0[idx] - target_hip
                        extra = np.r_[
                            extra,
                            0.012 * (change[1::2] if len(target) == 4 else change),
                        ]
                if not legacy:
                    extra[[0, 2, 6, 8]] = 0.0
                if getattr(s, "aligned", False):
                    extra = np.r_[extra, 0.018 * delta[-1] / 3]
                    if legacy:
                        extra = np.r_[extra, 0.006 * (x[[8, 14]] - x0[[8, 14]])]
                if gravity:
                    # Penalize the gravity lever of the complete upper body,
                    # not trunk lean. Leave arm and pelvis angles free.
                    extra = np.r_[extra, 0.032 * (lever() - rest)]
                    if legacy:
                        extra = np.r_[extra, 0.014 * excursion[[0, 6]] ** 4]
                if reach:
                    # Soft task-space variation of the offline example. Let
                    # IK distribute a forward reach between shoulder and elbow.
                    fraction = z / maximum
                    desired = initial[:, 0] * (1 - fraction) + arm * fraction
                    if getattr(s, "lift_hands", False):
                        # Soft wrist targets in world axes relative to the moving
                        # shoulder. Only used to propose an offline demonstration.
                        wrist_target = np.column_stack(
                            (desired, initial[:, 2] * (1 - fraction))
                        )
                        extra = np.r_[
                            extra, 0.02 * (span()[:, [0, 2]] - wrist_target).ravel()
                        ]
                    else:
                        extra = np.r_[extra, 0.006 * (span()[:, 0] - desired)]

            else:
                extra = np.empty(0)
            return np.r_[
                (com - base + [0, 0, z]) * com_weights(s),
                (p - heel).ravel(),
                0.15 * (r - rot).ravel(),
                0.008 * (move - target[:2]),
                0.0015 * (pitch - target[2]),
                0.001 * delta,
                extra,
            ]

        res = least_squares(
            errors,
            np.clip(nodes[-1] if maximum > 0.321 else prior, *limits),
            bounds=limits,
            gtol=1e-9,
            max_nfev=60 if maximum > 0.321 else 25,
        )
        nodes.append(res.x)
    if getattr(s, "mobile_com", False):
        s.free_shift = True
    if pelvis:
        # Start from the original branch. With the heel transform fixed,
        # a single forward continuation can get trapped at a hip stop.
        for i in range(1, len(nodes)):
            prior = nodes[i]
            z = depths[i]

            def project_pelvis(x, z=z, prior=prior):
                com, p, r = s.fk(s.pose(x))
                delta = x - prior
                return np.r_[
                    (com - base + [0, 0, z]) * com_weights(s),
                    (p - heel).ravel(),
                    0.15 * (r - rot).ravel(),
                    0.004 * delta,
                    0.055 * np.maximum(gap() - standing_gap + z, 0),
                    0.04 * (x[-1] - x0[-1]) * s.spine_gain,
                    0.022 * np.maximum(x[[8, 14]], 0) if legacy else np.empty(0),
                ]

            nodes[i] = least_squares(
                project_pelvis, prior, bounds=limits, gtol=1e-10, max_nfev=40
            ).x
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
                    (com - base + [0, 0, depths[i]]) * com_weights(s),
                    (p - heel).ravel(),
                    0.15 * (r - rot).ravel(),
                    0.004 * delta,
                ]

            nodes[i] = least_squares(
                project, nodes[i], bounds=limits, gtol=1e-10, max_nfev=40
            ).x
    return CubicSpline(depths, nodes, axis=0), base, heel, rot


def repair(s, xs, drop, base, heel, rot):
    limits = np.vstack(
        [np.tile([-np.inf, np.inf], (6, 1)), s.bounds(coupled_arms=True)]
    ).T
    poses = []
    for x, z in zip(xs, drop, strict=True):
        q = s.pose(x)
        if list(violations(s.m, q)):

            def objective(y, x=x, z=z):
                com, p, r = s.fk(s.pose(y))
                return np.r_[
                    (com - base + [0, 0, z]) * com_weights(s),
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
                (com[:2] - base[:2]) * com_weights(s, standing)[:2],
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
    if getattr(s, "mobile", False):
        nodes[-1] = curve(drop[i])
    xs[i:] = CubicSpline(z, nodes)(drop[i:] / drop[i])
    if getattr(s, "mobile", False):
        # Close the top without re-solving a second, incompatible deep branch.
        phase = drop[i:] / drop[i]
        mix = np.minimum(1, phase * 2)
        mix = mix**3 * (10 - 15 * mix + 6 * mix**2)
        xs[i:] += mix[:, None] * (curve(drop[i:]) - xs[i:])
    expected = drop.copy()
    expected[i:] = base[2] - CubicSpline(z, [s.fk(s.pose(x))[0][2] for x in nodes])(
        drop[i:] / drop[i]
    )
    if getattr(s, "mobile", False):
        expected[i:] += mix * (drop[i:] - expected[i:])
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
    balance=False,
    reach=False,
    lift_hands=False,
    pelvis=False,
    mobile_com=False,
    aligned=False,
    legacy_hip_prior=False,
    gravity=False,
    centered=False,
):
    if centered and not balance:
        raise ValueError("centered requires balance")
    if gravity and not balance:
        raise ValueError("gravity requires balance")
    if aligned and not balance:
        raise ValueError("aligned requires balance")
    if mobile_com and not pelvis:
        raise ValueError("mobile COM requires pelvis")
    if pelvis and not balance:
        raise ValueError("pelvis requires balance")
    reach = reach or lift_hands
    if reach and not balance:
        raise ValueError("reach requires balance")
    if balance and not trunk:
        raise ValueError("balance requires trunk")
    if depths is not None and (not depths or min(depths) <= 0):
        raise ValueError("positive depths required")
    if native:
        main = True
    from web_body import subject

    payload = src.read_bytes()
    spec = json.loads(payload)
    person = subject()
    if person and (
        len(spec["clips"]) != 1 or spec["clips"][0].get("subject") != person
    ):
        raise ValueError("wrong subject for Web retargeting")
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
        if balance:
            s.allow_balance()
            s.pelvis = pelvis
            s.mobile_com = mobile_com
            s.reach = reach
            s.lift_hands = lift_hands
            s.aligned = aligned
            s.legacy_hip_prior = legacy_hip_prior
            s.gravity = gravity
            s.centered = centered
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
                s.personalized = "subject" in c
                horizon, s.hip_guidance = reference_options(c, goals)
                s.hip_prior = c.get("hip_prior")
                curve, base, heel, rot = fit(
                    s,
                    seed,
                    profile(c),
                    native=native,
                    maximum=horizon / 1000,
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
                    invalid = [list(violations(s.m, row)) for row in q]
                    bad = sum(map(bool, invalid))
                    if bad:
                        counts = Counter(v[0] for frame in invalid for v in frame)
                        print(key, "IK limit frames", dict(counts), flush=True)
                    ok = not bad and dx <= 1 and angle <= 0.5 and dz <= 1
                    if centered:
                        ok = ok and np.max(abs(com[:, 0] - base[0])) <= 0.001
                    w.writerow([key, len(q), goal, dx, angle, dz, bad, int(ok)])
                    if ok:
                        v, acc = rates(s.m, q, 0.01)
                        np.savez(
                            out / f"{key}.npz",
                            knee_model=model_id(),
                            dt=0.01,
                            qpos=q,
                            qvel=v,
                            qacc=acc,
                            com=com,
                            goal_mm=goal,
                            clip_sha256=hashlib.sha256(payload).hexdigest(),
                            fit_depth_mm=horizon,
                            hip_guidance=s.hip_guidance,
                            trunk=trunk,
                            gravity=gravity,
                            centered=centered,
                            aligned=aligned,
                            legacy_hip_prior=legacy_hip_prior,
                            reach=reach,
                            pelvis=pelvis,
                            mobile_com=mobile_com,
                            lift_hands=lift_hands,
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
    parser.add_argument("--centered", action="store_true")
    parser.add_argument("--gravity", action="store_true")
    parser.add_argument(
        "--legacy-hip-prior", action="store_true", help="reproduce historical IK only"
    )
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--mobile-com", action="store_true")
    parser.add_argument("--pelvis", action="store_true")
    parser.add_argument("--lift-hands", action="store_true")
    parser.add_argument("--reach", action="store_true")
    parser.add_argument("--balance", action="store_true")
    parser.add_argument("--smooth", action="store_true")
    parser.add_argument("--trunk", action="store_true")
    parser.add_argument("--upright", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--depths", nargs="+", type=int)
    build(**vars(parser.parse_args()))
