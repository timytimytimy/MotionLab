"""Score three uninterrupted cycles from standing in native MuJoCo, without a world model."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from kit_compare import diagnose
from kit_squat import model, state
from kit_student import evaluate, score
from super_squat_phases import ROLES, phase_masks
from w0_imagine import (
    BODIES,
    TERMS,
    MotionLib,
    MuscleGeometry,
    Native,
    SkeletonKinematics,
    StepCtx,
    TrackingHeads,
    restore,
)


def recovery(trace, target_z, standing_knees):
    """Score the bottom-to-standing segment alone. Never count it as a complete rep."""
    h = trace["metrics"]
    loads = trace["loads"]
    remaining = target_z + h[:, 2]
    tail = remaining[-50:]
    speed = 100 * np.max(abs(np.diff(remaining[-51:])), initial=0)
    stable = (
        len(h) == trace["period"]
        and abs(tail).max() <= 10
        and speed < 60
        and np.max(abs(h[:, :2])) < 30
        and h[:, 3].max() < 30
        and loads[:, :, :2].min() > 0
        and loads[:, :, 2].max() < 1
        and abs(trace["joints"][-50:, 1::3] - standing_knees).max() < 5
    )
    return [
        {
            "recovered": bool(stable),
            "frames": len(h),
            "rise_mm": float(-h[:, 2].min()),
            "remaining_mm": float(remaining[-1]),
            "foot_mm": float(h[:, 3].max()),
        }
    ]


@torch.no_grad()
def assess(clips, weights, out, phase="standing", skip_kit=False):
    partial = phase != "standing"
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    files = [str(clips.parent / p) for p in clips.read_text().splitlines()]
    m = model()
    kin = SkeletonKinematics(BODIES, "cpu", m)
    motion = MotionLib(files, kin, 0.01, "cpu")
    h = TrackingHeads(kin, motion, MuscleGeometry(m, "cpu"))
    native = Native(m, kin, motion.ref_state(motion.clip_start))
    knee = [m.joint("knee_angle_" + s).qposadr[0] for s in "rl"]
    standing = [(d.subtree_com[1, 2], np.rad2deg(d.qpos[knee])) for d in native.batch]
    offsets = torch.zeros_like(motion.clip_start)
    if partial:
        mask = phase_masks(motion)[ROLES.index(phase)]
        for j, start in enumerate(motion.clip_start):
            period = int(motion.clip_len[j] - 1) // 3
            choices = mask[start : start + period].nonzero().flatten()
            offsets[j] = (
                motion.root_p[start : start + period, 2].argmin()
                if phase == "bottom"
                else choices[len(choices) // 2]
            )
        native = Native(m, kin, motion.ref_state(motion.clip_start + offsets))
    rise = [
        1000 * (z - d.subtree_com[1, 2])
        for (z, _), d in zip(standing, native.batch, strict=True)
    ]
    starts = [state(m, d)[1:] for d in native.batch]
    pi = restore(weights[0])[1].eval()
    for path in weights[int(skip_kit) :]:
        pi.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["pi"], strict=True
        )
        folder = out / (phase if partial else "") / path.stem
        folder.mkdir(exist_ok=True, parents=True)
        results = {}
        for k, file in enumerate(files):
            with np.load(file) as data:
                period = int(data["period"])
                depth = int(data["depth_mm"])
                if len(data["qpos"]) != 3 * period + 1:
                    raise ValueError("expected three complete cycles")
            reps = 1 if partial else 3
            period -= int(offsets[k])
            frames = torch.arange(period * reps) + motion.clip_start[k] + offsets[k]
            goals = h.goal(StepCtx(None, frames, None))
            last = torch.zeros(1, 354)
            i = 0

            def controller(d, x, j, goals=goals):
                nonlocal i, last
                native.batch = [d]
                ctx = StepCtx(native.read(), None, last)
                obs = torch.cat([getattr(h, key)(ctx) for key in TERMS], -1)
                last = pi(obs, goals[i : i + 1])
                i += 1
                return last[0].numpy()

            trace = evaluate(
                {"period": period, "initial": starts[k]},
                reps=reps,
                m=m,
                controller=controller,
            )
            rows = (
                recovery(trace, rise[k], standing[k][1])
                if partial
                else score(trace, depth)
            )
            valid, _, _ = diagnose(trace, None)
            rows[0].update(
                start_frame=int(offsets[k]),
                supported_steps=valid,
                initial_drop_mm=rise[k],
            )
            results[depth] = rows
            np.savez_compressed(folder / f"{depth}.npz", **trace)
            print(
                path.stem,
                depth,
                i,
                sum(row["recovered" if partial else "passed"] for row in rows),
                round(rows[0]["rise_mm" if partial else "depth_mm"], 1),
                flush=True,
            )
        (folder / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clips", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "weights",
        nargs="+",
        type=Path,
        help="KIT checkpoint first, then adapted checkpoints",
    )
    cli.add_argument("--bottom", dest="phase", action="store_const", const="bottom")
    cli.add_argument("--phase", choices=ROLES, default="standing")
    cli.set_defaults(phase="standing")
    cli.add_argument("--skip-kit", action="store_true")
    a = cli.parse_args()
    assess(a.clips, a.weights, a.out, a.phase, a.skip_kit)
