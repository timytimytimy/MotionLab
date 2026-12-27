"""Offline two-sided landmark fit. No data produced by this module may reset a trial."""

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from trc_domain import preimage
from trc_ranges import violations
from web_pressure import motion

BODIES = ("femur", "tibia", "talus", "toes", "humerus", "ulna", "capitate")


def project(points, camera):
    az, el, scale, u, v = camera
    c, s = np.cos(az), np.sin(az)
    a, b = np.cos(el), np.sin(el)
    return points @ np.array([[c, s, 0], [s * b, -c * b, -a]]).T * scale + [u, v]


def fit(
    s,
    standing,
    seeds,
    pixels,
    *,
    tighten=None,
    supported=True,
    neutral=True,
    depth_first=False,
    view=None,
    estimate_only=False,
    lumbar_band_deg=5,
):
    """Optimize pose and a single weak-perspective camera, holding both feet fixed."""
    base, heel, rot = s.fk(standing)
    ids = [s.m.body(name + "_" + side).id for side in "rl" for name in BODIES]
    hull = motion(s.m, standing[None], np.zeros((1, s.m.nv)))[-1][0]
    limits = s.bounds().copy()
    if estimate_only:
        for i, joint in enumerate(s.legs):
            if joint.name.startswith("hip_flexion_"):
                limits[i, 1] = np.pi
    for child, parent, gain in s.arm_links:
        i = s.pos.index(parent)
        j = s.m.joint(int(np.flatnonzero(s.m.jnt_qposadr == child)[0]))
        if j.limited[0]:
            limits[i] = preimage(limits[i], j.range, gain, 0.0)
    if neutral:
        band = np.radians(lumbar_band_deg) / s.spine_gain
        center = standing[s.pos[-1]]
        limits[-1] = [
            max(limits[-1, 0], center - band),
            min(limits[-1, 1], center + band),
        ]
    if tighten:
        for i, j in enumerate(s.legs):
            if j.name[:-2] == tighten:
                limits[i, 1] = (
                    0.0 if tighten == "hip_rotation" else limits[i, 1] - np.radians(5)
                )
    limits = np.vstack(
        [
            np.tile([-np.inf, np.inf], (6, 1)),
            limits,
            [[0.35, 1.35], [0, 0.5], [230, 460], [560, 820], [525, 675]],
        ]
    ).T
    if view is not None:
        limits[:, -5:-2] = np.asarray(view) + np.array([[-1e-9], [1e-9]])

    def objective(x, report=False):
        pose = s.pose(x[:-5])
        com, p, r = s.fk(pose)
        pts = s.d.xpos[ids]
        err = project(pts, x[-5:]) - pixels
        margin = -(hull[:, :2] @ com[:2] + hull[:, 2]).max()
        lumbar = (x[-6] - standing[s.pos[-1]]) * s.spine_gain
        if report:
            return pose, err, margin, lumbar
        return np.r_[
            400 * (p - heel).ravel(),
            60 * (r - rot).ravel(),
            100 * (com[1] - base[1]),
            400 * min(0, margin - 0.002) if supported else 0.0,
            (err / scale_weights).ravel(),
            (err[::7, 1] - err[1::7, 1]) * (0.03 if depth_first else 0.0),
            1.0 * (x[6:12] - x[12:18]),
            0.35 * (x[18:21] - x[21:24]),
            x[[3, 5]],
        ]

    scale_weights = (
        np.tile(np.array([1.8, 1, 1, 1.5, 1, 1.4, 1])[:, None], (2, 1)) * 330
    )
    best = None
    for q in seeds:
        turn = (
            Rotation.from_quat(np.roll(q[3:7], -1))
            * Rotation.from_quat(np.roll(s.q0[3:7], -1)).inv()
        )
        x0 = np.r_[
            q[:3] - s.q0[:3], turn.as_rotvec(), q[s.pos], 0.92, 0.20, 330, 725, 618
        ]
        res = least_squares(
            objective, np.clip(x0, *limits), bounds=limits, max_nfev=220, ftol=1e-8
        )
        pose, err, margin, lumbar = objective(res.x, True)
        if any(
            not (estimate_only and name.startswith("hip_flexion_"))
            for name, *_ in violations(s.m, pose)
        ):
            continue
        _com, p, r = s.fk(pose)
        heel_error = np.linalg.norm(p - heel, axis=1).max()
        angle = Rotation.from_matrix(r @ rot.transpose(0, 2, 1)).magnitude().max()
        if heel_error > 0.001 or angle > np.radians(0.5):
            continue
        if best is None or res.cost < best["cost"]:
            gaps = s.d.xpos[ids[0::7], 2] - s.d.xpos[ids[1::7], 2]
            best = {
                "cost": res.cost,
                "qpos": pose,
                "camera": res.x[-5:],
                "pixel_error": err,
                "rms": np.sqrt(np.mean((err**2).sum(1))),
                "gap_mm": gaps * 1000,
                "margin_mm": margin * 1000,
                "lumbar_deg": -np.degrees(lumbar),
                "joints": np.degrees(pose[s.pos]),
                "heel_mm": heel_error * 1000,
                "foot_deg": np.degrees(angle),
                "reset_allowed": False,
                "verified": False,
            }
    if best is None:
        raise ValueError("no admissible geometry")
    if estimate_only:
        # Out-of-domain FK is only a sensitivity analysis. Never export a pose.
        return {k: best[k] for k in ("rms", "lumbar_deg")} | {
            "hip_deg": best["joints"][[0, 6]].mean()
        }
    return best


def folding(points):
    """Projected trunk-to-thigh flexion relative to straight standing."""
    a, b = points[[4, 1]] - points[0]
    return np.degrees(np.arctan2(abs(a[0] * b[1] - a[1] * b[0]), -np.dot(a, b)))


def estimate(screen, standing, seeds, pixels, out):
    sides = pixels.reshape(2, 7, 2)
    print(
        "projected R L midpoint",
        *[round(folding(x), 2) for x in (*sides, sides.mean(axis=0))],
    )
    opts = {"view": (0.85, 0.19, 330), "depth_first": True}
    native = fit(screen, standing, seeds, pixels, **opts)
    with (out / "geometry_only.csv").open("w") as f:
        print("lumbar_deg,hip_deg,rms_px", file=f)
        for band in (5, 15, 30):
            r = fit(
                screen,
                standing,
                seeds + [native["qpos"]],
                pixels,
                estimate_only=True,
                lumbar_band_deg=band,
                **opts,
            )
            print(f"{r['lumbar_deg']:.2f},{r['hip_deg']:.2f},{r['rms']:.2f}", file=f)


def compare(screen, standing, seeds, pixels, out):
    """Use the same ankle transforms, scale and view in every sensitivity run."""
    from high_knee import model_id
    from web_inverse import frame

    baseline = []
    for case in (
        "native",
        "hip_rotation",
        "freeback",
        "hip_flexion",
        "ankle_angle",
        "knee_angle",
        "unsupported",
    ):
        result = fit(
            screen,
            standing,
            seeds + baseline,
            pixels,
            view=(0.85, 0.19, 330),
            depth_first=True,
            tighten=case if "_" in case else None,
            neutral=case != "freeback",
            supported=case != "unsupported",
        )
        q = result["qpos"]
        if case == "native":
            baseline = [q]
        v = np.zeros(screen.m.nv)
        com = screen.fk(q)[0]
        hull = motion(screen.m, q[None], v[None])[-1][0]
        margin = -(hull[:, :2] @ com[:2] + hull[:, 2]).max()
        _, residual, *_ = frame(screen, q, v, v, np.full(438, 0.05))
        np.savez(
            out / (case + ".npz"),
            **result,
            pts=pixels,
            knee_model=model_id(),
            residual=residual,
            actual_margin_mm=1000 * margin,
        )
        print(
            case,
            round(result["gap_mm"].mean(), 2),
            round(1000 * margin, 2),
            round(result["rms"], 2),
            flush=True,
        )


if __name__ == "__main__":
    import argparse
    import json
    import os
    from pathlib import Path

    from high_knee import check_model
    from rib_backward import DiscreteTrial
    from web_reference import WebScreen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path)
    parser.add_argument("reset_seed", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("references", nargs="+", type=Path)
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Extrapolate hip geometry only. No poses or training samples.",
    )
    args = parser.parse_args()
    pixels = np.asarray(json.loads(args.points.read_text()), dtype=float)
    if pixels.shape != (14, 2) or not np.isfinite(pixels).all():
        parser.error("expected 14 finite landmark pairs")
    with np.load(args.reset_seed) as data:
        check_model(data)
        standing = data["q0"]
    seeds = []
    for path in args.references:
        with np.load(path) as data:
            check_model(data)
            seeds.append(data["qpos"][data["com"][:, 2].argmin()])
    args.out.mkdir(parents=True, exist_ok=False)
    e = DiscreteTrial(task="dip", posture="girdle", ms=0.5, horizon=300)
    try:
        e.enable_contact()
        e.reset(seed=7)
        with np.load(Path(os.environ["D"]) / "squat/analysis.npz") as data:
            screen = WebScreen(e, data)
        screen.allow_balance()
        screen.enable_trunk()
        run = estimate if args.estimate_only else compare
        run(screen, standing, seeds, pixels, args.out)
    finally:
        e.close()
