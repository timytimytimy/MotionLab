"""One state-only clone across distinct starting stances, with independent rollouts."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from high_knee import check_model, model_id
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


class ResidualShepard(Shepard):
    """Train corrections relative to the demonstrated recruitment, not joint targets."""

    def __init__(self, encoder, rows, *, embedded=False):
        super().__init__(encoder, rows, embedded=embedded)
        self.register_buffer("clone", torch.zeros_like(self.head.weight))

    def forward(self, rows):
        k = self.features(rows)
        base = torch.nn.functional.linear(k, self.clone)
        # Scale exploration and the learned residual together. Keep every
        # muscle explorable even if it was silent in the demonstration.
        gain = base.abs() + 1 / base.shape[-1]
        dist = torch.distributions.Normal(
            base + gain * self.head(k), gain * self.log_shift.exp() * 0.001
        )
        return dist, self.value_net(k).flatten()


class LocalResidual(ResidualShepard):
    """Interpolate only between the closest two observed states, without a phase clock."""

    def features(self, rows):
        weights = super().features(rows)
        values, indices = weights.topk(2, dim=1)
        local = values / values.sum(1, keepdim=True)
        return torch.zeros_like(weights).scatter(1, indices, local)


class DepthShepard(Shepard):
    """Append a constant target drop in metres to the frozen state embedding."""

    def __init__(self, encoder, rows, goal_mm, *, embedded=False):
        self.goal_mm = goal_mm
        super().__init__(encoder, rows, embedded=embedded)

    def embed(self, rows):
        states = super().embed(rows)
        depth = torch.as_tensor(self.goal_mm, device=states.device, dtype=states.dtype)
        return torch.cat((states, depth.reshape(-1, 1).expand(len(rows), 1) / 1000), 1)


def corpus(paths, conditioned=False):
    rows, targets, tasks = [], [], {}
    names = None
    for path in paths:
        with np.load(path / "verified.npz") as a:
            check_model(a)
            stance = str(a["stance"])
            if conditioned:
                stance += "@" + str(int(a["goal_mm"]))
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


def reserve_score(limits):
    """Prefer less time at stops, then the largest worst-side flexion reserve."""
    rows = limits["joints"]
    selected = [
        rows[name + "_" + side]
        for name in ("ankle_angle", "hip_flexion", "knee_angle")
        for side in "rl"
    ]
    if limits["substeps"] <= 0:
        raise ValueError("missing audit")
    if any(
        not np.isfinite([r["upper_deg"], r["peak_deg"]]).all()
        or not 0 <= r["stop_rows"] <= limits["substeps"]
        for r in selected
    ):
        raise ValueError("invalid limit report")
    margin = min(r["upper_deg"] - r["peak_deg"] for r in selected)
    return sum(r["stop_rows"] for r in selected), -margin


def select_plans(plans):
    """Choose among independently verified equal-depth trials of the same stance."""
    best = {}
    for plan in plans:
        directory = plan.with_suffix("")
        with np.load(plan) as a, np.load(directory / "verified.npz") as b:
            key = str(a["stance"])
            goal = int(a["goal_mm"])
            if (
                key != str(b["stance"])
                or goal != int(b["goal_mm"])
                or a["reason"] != "recovered"
                or b["reason"] != "recovered"
                or b["lock"] < 50
                or b["contact"] != "mesh-normal-v2"
            ):
                raise ValueError("invalid demonstration")
            np.testing.assert_array_equal(a["names"], b["names"])
            np.testing.assert_array_equal(a["qpos"], b["qpos"])
            np.testing.assert_array_equal(a["u"], b["u"])
            limits = json.loads(str(a["limits"]))
            if limits["substeps"] != 20 * len(b["u"]):
                raise ValueError("incomplete audit")
            score = reserve_score(limits)
            if key in best and best[key][1] != goal:
                raise ValueError("unmatched goal")
            if key not in best or score < best[key][0]:
                best[key] = (score, goal, directory)
    return [v[2] for v in best.values()]


def fit(out, paths, gaussian=False, conditioned=False):
    rows, targets, tasks, names = corpus(paths, conditioned)
    if conditioned and gaussian:
        raise ValueError("depth conditioning requires Shepard")
    stance = next(iter(tasks))
    t = setup(tasks[stance], stance.split("@")[0])
    try:
        np.testing.assert_array_equal(t.env.session.names, names)
        if conditioned:
            goals = []
            for path in paths:
                with np.load(path / "verified.npz") as a:
                    goals.extend([int(a["goal_mm"])] * len(a["x"]))
            p = DepthShepard(Frozen(t), rows, goals)
        else:
            p = (Interpolant if gaussian else Shepard)(Frozen(t), rows)
        error = p.fit(rows, targets)
        if not np.isfinite(error):
            raise ValueError("fit failed")
        out.mkdir(parents=True, exist_ok=False)
        torch.save(
            {
                "state": p.state_dict(),
                "knee_model": model_id(),
                "tasks": tasks,
                "names": names.tolist(),
                "rmse": error,
                "gaussian": gaussian,
                "conditioned": conditioned,
            },
            out / "bc.pt",
        )
        print(json.dumps({"tasks": tasks, "n": len(rows), "rmse": error}))
    finally:
        t.env.close()


def rollout(out, stance):
    checkpoint = torch.load(out / "bc.pt", weights_only=True, map_location="cpu")
    check_model(checkpoint)
    goals = set(checkpoint["tasks"].values())
    if stance not in checkpoint["tasks"] and len(goals) != 1:
        raise ValueError("held-out rollout requires a single training goal")
    conditioned = checkpoint.get("conditioned", False)
    if conditioned and stance not in checkpoint["tasks"]:
        raise ValueError("expected stance@depth from checkpoint")
    goal = checkpoint["tasks"].get(stance, next(iter(goals)))
    t = setup(goal, stance.split("@")[0] if conditioned else stance)
    try:
        np.testing.assert_array_equal(t.env.session.names, checkpoint["names"])
        centers = checkpoint["state"]["centers"]
        if checkpoint.get("start") == "local":
            policy = LocalResidual(Frozen(t), centers, embedded=True)
        elif checkpoint.get("start") == "residual":
            policy = ResidualShepard(Frozen(t), centers, embedded=True)
        elif conditioned:
            policy = DepthShepard(Frozen(t), centers, goal, embedded=True)
        else:
            policy = (Interpolant if checkpoint.get("gaussian", True) else Shepard)(
                Frozen(t), centers, embedded=True
            )
        policy.load_state_dict(checkpoint["state"])
        policy.eval()
        report = evaluate(t, policy, out / (stance + ".npz"))
        report["limits"] = t.env.session.live.knee.stops.foot_report(t.env.m)
        (out / (stance + ".json")).write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
    finally:
        t.env.close()


def render(out, focus=None):
    checkpoint = torch.load(out / "bc.pt", weights_only=True, map_location="cpu")
    check_model(checkpoint)
    tasks = checkpoint["tasks"]
    target = out
    if focus:
        tasks = {focus: tasks[focus]}
        target = out / focus
        target.mkdir(exist_ok=True)
    if len(tasks) not in (1, 2, 3):
        raise ValueError("expected one to three stances")
    runs = []
    for stance in tasks:
        with np.load(out / (stance + ".npz")) as a:
            check_model(a)
            runs.append(dict(a))
    with (
        renderer(runs[0]["names"]) as scene,
        (target / "comparison.csv").open("w") as f,
    ):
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
            if "tissue" in a and a["tissue"].size:
                t = a["tissue"]
                if t.shape != (20 * len(a["depth"]), 5):
                    raise ValueError("contact clock")
                for side, k in zip("rl", (0, 2), strict=True):
                    r["calf_" + side + "_peak_N"] = t[:, k].max()
                    r["calf_" + side + "_ms"] = np.count_nonzero(t[:, k]) * 0.5
                r["calf_work_J"] = t[:, 4].sum() * 0.0005
            report = out / (stance + ".json")
            if report.exists():
                limits = json.loads(report.read_text()).get("limits")
                if limits:
                    for side in "rl":
                        ms = limits["joints"]["ankle_angle_" + side]["stop_rows"] * 0.5
                        a["ankle_" + side + "_ms"] = r["ankle_" + side + "_ms"] = ms
            r.update(
                stance=stance,
                heel_width_mm=width,
                support_windows=int(np.count_nonzero(a["support"])),
                total_windows=len(a["support"]),
                supported_at_bottom=bool(a["support"][r["frame"] - 1]),
                goal_mm=tasks[stance],
                hip_above_knee_mm=1000 * (end[2, 1] - end[1, 1]),
                reason=str(a["reason"]),
            )
            if not i:
                writer = csv.DictWriter(f, list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            yaw = []
            for side in "rl":
                axis = (
                    scene.d.body("toes_" + side).xpos
                    - scene.d.body("calcn_" + side).xpos
                )
                yaw.append(
                    np.degrees(np.arctan2(axis[1], axis[0]))
                    * (1 if side == "l" else -1)
                )
            a["depth"] = np.r_[0, a["depth"]]
            if "@" in stance:
                labels.append(f"足跟 {width:.0f} mm   ·   目标 {tasks[stance]} mm")
                continue
            labels.append(f"足跟 {width:.0f} mm    ·    外八 {np.mean(yaw):.0f}°")
        video(
            target / "widths.mp4",
            frames(
                scene,
                runs,
                max(tasks.values()),
                target,
                labels=labels,
                policy_label=(
                    "残差 PPO"
                    if checkpoint["start"] in ("residual", "local")
                    else "PPO"
                )
                if "decisions" in checkpoint
                else None,
            ),
        )


def compare_bottom(out, paths, labels):
    """Compare the lowest COM of separate successful trials at one stance."""
    import csv

    import mujoco as mj
    from PIL import Image, ImageDraw
    from squat_view import BG, BLUE, GOLD, TEAL, WHITE, text
    from web_technique import measure
    from whole_body_replay import renderer

    out.mkdir(parents=True, exist_ok=True)
    stance, goals, runs = None, [], []
    for path in paths:
        with np.load(path) as data:
            runs.append(dict(data))
        task = torch.load(path.parent / "bc.pt", weights_only=True)["tasks"]
        stance = stance or path.stem
        if path.stem != stance or stance not in task:
            raise ValueError("expected matched stance")
        goals.append(task[stance])
    img = Image.new("RGB", (1600, 1050), BG)
    draw = ImageDraw.Draw(img)
    text(
        draw,
        52,
        32,
        f"MotionLab    /    最低点对照    ·    足跟间距 {stance.split('-')[0]} mm",
        36,
    )
    with renderer(runs[0]["names"]) as scene, (out / "bottom.csv").open("w") as f:
        for i, (run, goal, color) in enumerate(
            zip(runs, goals, [BLUE, GOLD, TEAL], strict=True)
        ):
            np.testing.assert_array_equal(run["names"], runs[0]["names"])
            np.testing.assert_array_equal(run["qpos"][0], runs[0]["qpos"][0])
            r, _, end = measure(scene.m, scene.d, run)
            r.update(
                model=paths[i].parent.name,
                goal_mm=goal,
                hip_above_knee_mm=1000 * (end[2, 1] - end[1, 1]),
            )
            if i == 0:
                writer = csv.DictWriter(f, list(r), lineterminator="\n")
                writer.writeheader()
            writer.writerow(r)
            k = r["frame"]
            q = run["qpos"][k]
            scene.d.qpos[:] = q
            mj.mj_kinematics(scene.m, scene.d)
            mj.mj_comPos(scene.m, scene.d)
            pic = scene.render(
                q, run["act"][k, :416], scene.d.subtree_com[1].copy(), [], 0
            )
            x = 275 + i * 525
            img.paste(pic.resize((480, 544), Image.Resampling.LANCZOS), (x - 240, 141))
            text(
                draw,
                x,
                108,
                f"{labels[i] if labels else paths[i].parent.name}    /    {goal} mm",
                27,
                color,
                "ma",
            )
            for j, (name, key, unit) in enumerate(
                [
                    ("踝背屈", "ankle_bottom_deg", "°"),
                    ("屈膝", "knee_bottom_deg", "°"),
                    ("屈髋", "hip_bottom_deg", "°"),
                    ("膝前移", "knee_forward_mm", " mm"),
                    (
                        "髋低于膝" if r["hip_above_knee_mm"] < 0 else "髋高于膝",
                        "hip_above_knee_mm",
                        " mm",
                    ),
                ]
            ):
                value = abs(r[key]) if key == "hip_above_knee_mm" else r[key]
                text(draw, x - 150, 682 + j * 55, name, 27, WHITE)
                text(draw, x + 150, 682 + j * 55, f"{value:.1f}{unit}", 27, color, "ra")
    text(
        draw,
        50,
        990,
        "各自重心最低帧    ·    关节角度为双侧平均绝对角度    ·    膝前移相对踝与各自初态",
        23,
        WHITE,
    )
    img.save(out / "angles.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--gaussian", action="store_true")
    parser.add_argument("--labels", nargs=3)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--select-fit", type=Path, nargs="+")
    actions.add_argument("--fit-depth", type=Path, nargs="+")
    actions.add_argument("--fit", type=Path, nargs="+")
    actions.add_argument("--rollout")
    actions.add_argument("--compare", type=Path, nargs=3)
    actions.add_argument("--focus")
    actions.add_argument("--render", action="store_true")
    a = parser.parse_args()
    if a.select_fit:
        paths = select_plans(a.select_fit)
        fit(a.out, paths, a.gaussian)
        (a.out / "selection.json").write_text(json.dumps([str(p) for p in paths]))
    elif a.fit_depth:
        fit(a.out, a.fit_depth, a.gaussian, conditioned=True)
    elif a.fit:
        fit(a.out, a.fit, a.gaussian)
    elif a.compare:
        compare_bottom(a.out, a.compare, a.labels)
    elif a.rollout:
        rollout(a.out, a.rollout)
    else:
        render(a.out, a.focus)
