"""Make kinematic targets and reset poses from Web geometry only. No policy assets."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from motionlab.body.anatomy import FEET
from motionlab.body.physics import independent, mj, model, recruit, retarget, tangent

HORIZONS = (8, 16, 32)
TRAIN_DEPTHS = (60, 100, 140, 160, 200)
VALID_DEPTHS = (80, 180)
DT = 0.01
STARTS = np.repeat(np.arange(5), [4, 4, 5, 5, 2])
TRACK_JOINTS = (
    "hip_flexion",
    "knee_angle",
    "hip_adduction",
    "hip_rotation",
    "ankle_angle",
)
TRACK_NAMES = tuple(f"{name}_{side}" for name in TRACK_JOINTS for side in "rl")


def track_ids(m):
    return np.array([m.joint(name).qposadr[0] for name in TRACK_NAMES])


def geom(m, q):
    d = mj.MjData(m)
    d.qpos[:] = q
    mj.mj_forward(m, d)
    return d


def angles(xy):
    direction = xy[..., 1::2, :] - xy[..., ::2, :]
    return np.arctan2(direction[..., 1], direction[..., 0])


def kin(q, v, com, goal, peak, rise):
    """Shared kinematic inputs in model coordinates, with no time or phase clock."""
    return np.column_stack((q, v / 3, com * 5, goal / 200, peak / 200, rise)).astype(
        "f"
    )


def future(q, com):
    # Joint coordinates in radians and COM in metres. Predict changes, not poses.
    return np.column_stack((q / 0.25, com / 0.05)).astype("f")


def targets(x):
    n = len(x) - max(HORIZONS)
    return np.stack([x[h : h + n] - x[:n] for h in HORIZONS], axis=1)


def library(web, out):
    m = model()
    vel, pos = tangent(m)
    independent_ids = independent(m)
    floor = m.geom("floor").id
    feet = [m.body(n).id for n in FEET]
    clips, reset, source = [], [], {}
    # Per-clip absolute angles for reward only. Keep held-out trajectories separate.
    tracked = track_ids(m)
    refs = {"train": [], "valid": []}
    info = {"train": [], "valid": []}
    reset_ref = []
    data = {"train": [], "valid": []}
    for goal in TRAIN_DEPTHS + VALID_DEPTHS:
        path = web / f"web-{goal if goal in (40, 60, 120) else 320}.npz"
        source[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        raw = np.asarray(retarget(m, web, goal)["qpos"])
        if goal == TRAIN_DEPTHS[0]:
            stand = raw[0]
            d = geom(m, stand)
            c0 = d.subtree_com[1].copy()
            f0 = d.xpos[feet, :2].copy()
            u0, err = recruit(m, stand)
            print("reset", err, "support", d.sensordata, flush=True)
        # Give all offline examples the same start and end pose before geometry checks.
        raw[0] = raw[-1] = stand
        # Duration changes only provide targets and initial states. No timing
        # signal is exposed to the policy at training time or at inference.
        for duration in (170, 210, 250):
            q = PchipInterpolator(np.linspace(0, 1, len(raw)), raw, axis=0)(
                np.linspace(0, 1, duration + 1)
            )
            q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
            q = np.concatenate([q, np.repeat(q[-1:], 50, axis=0)])
            v = np.zeros((len(q), m.nv))
            c, points, overlaps = [], [], []
            d = mj.MjData(m)
            for j, row in enumerate(q):
                if j:
                    mj.mj_differentiatePos(m, v[j], DT, q[j - 1], row)
                d.qpos[:] = row
                mj.mj_forward(m, d)
                c.append(d.subtree_com[1].copy() - c0)
                points.append(d.xpos[feet, :2] - f0)
                overlaps.extend(
                    -contact.dist for contact in d.contact if floor not in contact.geom
                )
            c = np.array(c)
            mm = -c[:, 2] * 1000
            peak = np.maximum.accumulate(mm).clip(0)
            rise = np.maximum.accumulate(((peak - mm) / goal).clip(0, 1))
            bottom = int(mm.argmax())
            vals = q[:, m.jnt_qposadr[independent_ids]]
            lo, hi = m.jnt_range[independent_ids].T
            over = float(np.maximum(vals - hi, lo - vals).max(initial=0))
            drift = float(np.linalg.norm(points, axis=-1).max() * 1000)
            bad = max([0.0, *overlaps]) * 1000
            split = "train" if goal in TRAIN_DEPTHS else "valid"
            clips.append(
                {
                    "goal": goal,
                    "duration": duration,
                    "split": split,
                    "drop_mm": float(mm.max()),
                    "foot_mm": drift,
                    "over_rad": over,
                    "self_overlap_mm": bad,
                }
            )
            if abs(mm.max() - goal) > 2 or drift > 6 or over > 1e-5 or bad > 1e-4:
                print("reject geometry", clips[-1], flush=True)
                clips[-1]["split"] = "rejected"
                continue
            obs = kin(
                q[:, pos] - stand[pos], v[:, vel], c, np.full(len(c), goal), peak, rise
            )
            y = targets(future(vals, c))
            data[split].append((obs[: len(y)], y))
            clip_id = len(refs[split])
            info[split].append((goal, duration, len(q)))
            refs[split].append(q[:, tracked])
            if split == "train":
                for phase, i in enumerate(
                    [
                        0,
                        int(0.53 * bottom),
                        int(0.8 * bottom),
                        bottom,
                        bottom + int(0.48 * (duration - bottom)),
                    ]
                ):
                    reset_ref.append((clip_id, i))
                    a, res = recruit(m, q[i])
                    reset.append(
                        np.r_[goal, phase, peak[i], rise[i], res, q[i], v[i], a]
                    )
        print(goal, clips[-1], flush=True)
    (out / "web.json").write_text(
        json.dumps(
            {
                "clips": clips,
                "sources": source,
                "origin_sha": hashlib.sha256(
                    (web / "web-40.npz").read_bytes()
                ).hexdigest(),
            },
            indent=2,
        )
    )
    arrays = {"reset": np.asarray(reset), "stand": stand, "activation": u0}
    arrays["track_names"] = np.array(TRACK_NAMES)
    arrays["reset_ref"] = np.array(reset_ref, dtype=int)
    for split, items in data.items():
        length = max(len(a) for a in refs[split])
        arrays[split + "_angles"] = np.stack(
            [
                np.pad(a, ((0, length - len(a)), (0, 0)), mode="edge")
                for a in refs[split]
            ]
        )
        arrays[split + "_clips"] = np.array(info[split], dtype=int)
        arrays[split + "_x"], arrays[split + "_y"] = [
            np.concatenate(k) for k in zip(*items, strict=True)
        ]
    np.savez_compressed(out / "web.npz", **arrays)
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    library(args.web, args.out)
