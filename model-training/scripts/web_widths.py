"""One state-only clone across distinct starting stances, with independent rollouts."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from squat_distill import evaluate
from squat_view import video
from web_compare import frames
from web_learn import Frozen, Interpolant, setup
from web_technique import measure
from whole_body_replay import renderer


class Shepard(Interpolant):
    """Inverse-distance BC in frozen feature space, exact at distinct sample sites."""

    def features(self, rows):
        d = torch.cdist(
            self.embed(rows), self.centers, compute_mode="donot_use_mm_for_euclid_dist"
        )
        # Normalize before taking the inverse power to avoid overflow.
        smallest = d.amin(1, keepdim=True)
        relative = smallest / d.clamp_min(torch.finfo(d.dtype).tiny)
        w = torch.where(d == 0, 1.0, relative.square().square())
        return w / w.sum(1, keepdim=True)


def corpus(paths):
    rows, targets, tasks = [], [], {}
    names = None
    for path in paths:
        with np.load(path / "verified.npz") as a:
            stance = str(a["stance"])
            if stance in tasks:
                raise ValueError("conflicting demonstrations for one reset")
            if (
                a["reason"] != "recovered"
                or a["lock"] < 50
                or a["contact"] != "mesh-normal-v2"
            ):
                raise ValueError("unverified demonstration")
            x, u = a["x"], a["u"]
            if not (
                u.shape == (len(x), 438)
                and len(x) > 0
                and np.isfinite(x).all()
                and np.all((u >= 0) & (u <= 1))
            ):
                raise ValueError("unaligned state and excitation")
            if names is None:
                names = a["names"]
            np.testing.assert_array_equal(a["names"], names)
            rows.append(torch.from_numpy(x))
            targets.append(torch.from_numpy(u).double())
            tasks[stance] = int(a["goal_mm"])
    return torch.cat(rows), torch.cat(targets), tasks, names


def fit(out, paths, gaussian=False):
    rows, targets, tasks, names = corpus(paths)
    stance = next(iter(tasks))
    t = setup(tasks[stance], stance)
    try:
        np.testing.assert_array_equal(t.env.session.names, names)
        p = (Interpolant if gaussian else Shepard)(Frozen(t), rows)
        error = p.fit(rows, targets)
        if not np.isfinite(error):
            raise ValueError("fit failed")
        out.mkdir(parents=True, exist_ok=False)
        torch.save(
            {
                "state": p.state_dict(),
                "tasks": tasks,
                "names": names.tolist(),
                "rmse": error,
                "gaussian": gaussian,
            },
            out / "bc.pt",
        )
        print(json.dumps({"tasks": tasks, "n": len(rows), "rmse": error}))
    finally:
        t.env.close()


def rollout(out, stance):
    checkpoint = torch.load(out / "bc.pt", weights_only=True, map_location="cpu")
    goals = set(checkpoint["tasks"].values())
    if stance not in checkpoint["tasks"] and len(goals) != 1:
        raise ValueError("held-out rollout requires a single training goal")
    t = setup(checkpoint["tasks"].get(stance, next(iter(goals))), stance)
    try:
        np.testing.assert_array_equal(t.env.session.names, checkpoint["names"])
        policy = (Interpolant if checkpoint.get("gaussian", True) else Shepard)(
            Frozen(t), checkpoint["state"]["centers"], embedded=True
        )
        policy.load_state_dict(checkpoint["state"])
        policy.eval()
        report = evaluate(t, policy, out / (stance + ".npz"))
        (out / (stance + ".json")).write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
    finally:
        t.env.close()


def render(out):
    tasks = torch.load(out / "bc.pt", weights_only=True)["tasks"]
    if len(tasks) not in (2, 3):
        raise ValueError("comparison requires two or three stances")
    runs = []
    for stance in tasks:
        with np.load(out / (stance + ".npz")) as a:
            runs.append(dict(a))
    with renderer(runs[0]["names"]) as scene, (out / "comparison.csv").open("w") as f:
        labels = []
        for i, (stance, a) in enumerate(zip(tasks, runs, strict=True)):
            np.testing.assert_array_equal(a["names"], runs[0]["names"])
            r, _, end = measure(scene.m, scene.d, a)
            scene.d.qpos[:] = a["qpos"][0]
            mj.mj_kinematics(scene.m, scene.d)
            width = (
                np.linalg.norm(
                    (scene.d.body("calcn_r").xpos - scene.d.body("calcn_l").xpos)[:2]
                )
                * 1000
            )
            r.update(
                stance=stance,
                heel_width_mm=width,
                goal_mm=tasks[stance],
                hip_above_knee_mm=1000 * (end[2, 1] - end[1, 1]),
                reason=str(a["reason"]),
            )
            if not i:
                writer = csv.DictWriter(f, list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            labels.append(f"足跟间距 {width:.0f} mm")
            a["depth"] = np.r_[0, a["depth"]]
        video(
            out / "widths.mp4",
            frames(scene, runs, max(tasks.values()), out, labels=labels),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--gaussian", action="store_true")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--fit", type=Path, nargs="+")
    actions.add_argument("--rollout")
    actions.add_argument("--render", action="store_true")
    a = parser.parse_args()
    if a.fit:
        fit(a.out, a.fit, a.gaussian)
    elif a.rollout:
        rollout(a.out, a.rollout)
    else:
        render(a.out)
