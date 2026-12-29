"""Replay stored references through FK and the reset checks. No policy or optimization."""

from collections import Counter
import csv
from pathlib import Path
import json

import numpy as np

from motionlab.body.high_flexion import source, tracking_body
from motionlab.body.physics import independent, mj
from motionlab.body.spine import SHARES
from motionlab.body.subjects import Shape
from motionlab.data.clip_store import catalogue, load_record
from motionlab.data.reference import feasibility
from motionlab.data.reference_plan import band, proposal
from motionlab.data.tracking import partition, prepare
from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.phase_starts import candidates, qualify
from motionlab.evaluation.reference_quality import measure

OUT = Path("runs/experiments/reference-audit-800")
LIBRARIES = ("library", "dev-deep", "dev-contact")


def write(name, rows):
    with (OUT / name).open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_frames(m, a, ref):
    q, v = a["qpos"], a["qvel"]
    ticks = a["decision_frames"]
    down, hold, up = np.array(ref.row["case"]["clock_cs"]) * 5
    np.testing.assert_array_equal(ticks, np.arange(0, len(q), 20))
    np.testing.assert_array_equal(ref.points, a["points_m"][ticks])
    np.testing.assert_array_equal(ref.velocity, a["velocity_mps"][ticks])
    # Stored qvel is a central difference except at clamped endpoints and holds.
    diff = np.zeros_like(v)
    for t in range(1, len(q) - 1):
        mj.mj_differentiatePos(m, diff[t], 0.004, q[t - 1], q[t + 1])
    moving = np.ones(len(q), dtype=bool)
    moving[down : down + hold + 1] = False
    moving[down + hold + up :] = False
    np.testing.assert_allclose(diff[moving], v[moving], rtol=0, atol=1e-10)
    assert not v[~moving].any() and not v[0].any()
    np.testing.assert_allclose(q[-301:] - q[0], 0, rtol=0, atol=1e-9)
    # Velocity from an analytical body Jacobian independently checks marker semantics.
    d = mj.MjData(m)
    ids = [m.body(k).id for k in TRACK]
    J = np.empty((3, m.nv))
    jac_error = 0.0
    for t in ticks:
        d.qpos[:] = q[t]
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        for k, body in enumerate(ids):
            mj.mj_jacBody(m, d, J, None, body)
            error = np.linalg.norm(J @ v[t] - a["velocity_mps"][t, k])
            jac_error = max(jac_error, error)
    web = ref.row["web"]["body"]
    np.testing.assert_allclose(
        ref.condition[1:3], [web["thigh"], web["shin"]], atol=1e-10
    )
    np.testing.assert_allclose(ref.condition[4:].mean(), web["toe"], atol=1e-10)
    heel = 1000 * (d.body("calcn_l").xpos - d.body("calcn_r").xpos)
    knee = a["knee_angle_deg"]
    j = np.array([m.joint(f"knee_angle_{s}").qposadr[0] for s in "rl"])
    np.testing.assert_allclose(np.rad2deg(q[:, j]), knee)
    q0 = a["standing_activation"]
    assert q0.shape == (354,) and q0.min() >= 0 and q0.max() <= 1 and q0.any()
    first = a["points_m"][20] - a["points_m"][0]
    return dict(
        frames=len(q),
        decisions=len(ticks) - 1,
        max_velocity_error_mps=jac_error,
        max_clamped_diff=float(np.max(abs(diff[~moving]))),
        actual_thigh_mm=1000 * ref.condition[1],
        actual_shin_mm=1000 * ref.condition[2],
        actual_lumbar_mm=1000 * ref.condition[3],
        heel_forward_mm=heel[0],
        heel_height_mm=heel[2],
        width_error_mm=abs(heel[1] - ref.row["case"]["width"]),
        toe_error_deg=max(abs(ref.condition[4:] - ref.row["case"]["toe"])),
        activation_min=q0.min(),
        activation_max=q0.max(),
        web_knee_deg=a["web_knee_deg"].max(),
        knee_start_deg=knee[0].mean(),
        min_knee_40_deg=(knee[20] - knee[0]).min(),
        min_knee_200_deg=(knee[100] - knee[0]).min(),
        min_knee_descent_diff_deg=np.diff(knee[: down + 1], axis=0).min(),
        max_knee_ascent_diff_deg=np.diff(knee[down + hold :], axis=0).max(),
        first_marker_mm=np.linalg.norm(first) * 1000,
        first_com_mm=a["depth_mm"][20],
        target_hold_frames=hold + 1,
        contact_frames=(a["compression_mm"] > 0).all(1).sum(),
    )


def between(m, a):
    """Audit previously unscreened 20 ms midpoints independently of stored residuals."""
    v = a["qvel"]
    acc = np.gradient(v, 0.002, axis=0)
    scale = np.ones(6 + len(independent(m)))
    scale[6:9] = SHARES[0]
    ticks = np.setdiff1d(a["decision_frames"][:-1] + 10, a["inverse_ticks"])
    rows = [
        feasibility(m, a["qpos"][i], v[i], acc[i], coordinate_scale=scale)
        for i in ticks
    ]
    return dict(
        mid_count=len(rows),
        mid_force_N=max(r["root_force_N"] for r in rows),
        mid_moment_Nm=max(r["root_moment_Nm"] for r in rows),
        mid_joint_Nm=max(r["joint_Nm"] for r in rows),
        mid_foot_N=min(min(r["foot_N"]) for r in rows),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    donor = source(Path("runs/experiments/65/donor/knee.npz"))
    rows, starts, seen = [], [], set()
    shapes, cells = {}, {}
    for library in LIBRARIES:
        root = Path(f"runs/teacher-{library}-v2")
        records = catalogue(root)
        for split in {r["case"]["split"] for r in records}:
            assert partition(root, TRACK, split) == [
                r for r in records if r["case"]["split"] == split
            ]
        previous = None
        for row in records:
            c = row["case"]
            shape = tuple(c["shape"])
            if shape != previous:
                m = tracking_body(donor, Shape(*shape))
                previous = shape
            assert shapes.setdefault(shape, c["split"]) == c["split"]
            assert (
                cells.setdefault(band(c["width"], c["toe"]), c["split"]) == c["split"]
            )
            assert row["motion"] not in seen
            seen.add(row["motion"])
            a = load_record(root, row)
            assert all(np.isfinite(x).all() for x in a.values())
            ref = prepare(m, root, row)
            extra = check_frames(m, a, ref)
            trace, metrics, reasons = measure(m, a, ref.q[0], c)
            if reasons:
                raise ValueError((library, c["slot"], reasons))
            for key, value in trace.items():
                np.testing.assert_allclose(a[key], value, atol=1e-8, rtol=1e-8)
            for key, value in metrics.items():
                if isinstance(value, str):
                    assert value == row["metrics"][key]
                else:
                    np.testing.assert_allclose(
                        row["metrics"][key], value, atol=1e-8, rtol=1e-8
                    )
            extra.update(between(m, a))
            # No actor. Repeat only the existing five-phase initialization test on train.
            if c["split"] == "train":
                proposed = candidates([ref], [m], seed=7, per_phase=1)
                _, check = qualify([ref], [m], proposed, threads=1)
                starts.extend(check)
                write("starts.csv", starts)
            rows.append(
                dict(
                    library=library,
                    slot=c["slot"],
                    file=row["file"],
                    split=c["split"],
                    requested=c["requested"],
                    shape=shape,
                    width=c["width"],
                    toe=c["toe"],
                    arms=c["arms"],
                    **metrics,
                    **extra,
                )
            )
            write("clips.csv", rows)
            print(
                library,
                c["slot"],
                metrics["achieved"],
                f"{metrics['depth_mm']:.2f}",
                flush=True,
            )
    cfg = json.loads(Path("configs/squat-library.json").read_text())
    plan = [proposal(cfg, i, 0) for i in range(800)]
    # Only inspect the plan in memory. Do not generate any trajectory.
    print("clips", len(seen), "bodies", len(shapes), "footprint cells", len(cells))
    print(
        "plan only",
        Counter(c["split"] for c in plan),
        Counter(c.get("target_grade") for c in plan),
    )
    print(
        "bodies by split",
        Counter(split for split, _ in {(c["split"], tuple(c["shape"])) for c in plan}),
    )
    print(
        "first-request width counts",
        np.histogram([c["width"] for c in plan], bins=np.arange(250, 551, 50))[0],
    )
    print(
        "first-request deep arms",
        Counter(c["arms"] for c in plan if c["requested"] == "deep"),
    )
    print("training starts", sum(r["passed"] for r in starts), "/", len(starts))


if __name__ == "__main__":
    main()
