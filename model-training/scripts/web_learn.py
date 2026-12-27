"""Independent open-loop verification before state-only BC on Web plans."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from high_knee import model_id
from squat_distill import Student, begin, evaluate, simulate, stance_pose
from squat_tracking import Tracker
from squat_transfer import open_body
from whole_body_ab import row


class Frozen(torch.nn.Module):
    def __init__(self, t):
        super().__init__()
        self.teacher = t.model

    def forward(self, rows):
        x, g, h, s = rows[:, :2686].split([2141, 277, 204, 64], 1)
        features = self.teacher.logits(x, g, h, s)[0].tanh()
        return (SimpleNamespace(mean=features),)


def setup(goal, stance="native"):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    e, br, pi = open_body(stance=stance_pose(Path(os.environ["D"]), stance))
    neutral = pi.goal_norm.mean.detach().reshape(1, 277)
    t = SimpleNamespace(
        env=e,
        br=br,
        model=Tracker(pi, br.actor),
        goals=neutral,
        depth_mm=goal,
        stance=stance,
        motion=None,
    )
    t.initial = torch.cat([row(t, 0), torch.Tensor(e.bias)[None]], 1)
    e.close()
    e.enable_contact()
    return t


class Interpolant(Student):
    """Use the same precision and observation encoding for fitting and rollout."""

    @torch.no_grad()
    def embed(self, rows):
        return torch.cat([super(Interpolant, self).embed(x) for x in rows.split(1)])

    @torch.no_grad()
    def fit(self, rows, target):
        k = self.features(rows)
        self.head.weight.copy_(torch.linalg.solve(k, target).T)
        return float((self.head(k) - target).square().mean().sqrt())


def train(source, out, refit=False, ridge=False, verify_only=False):
    out.mkdir(parents=True, exist_ok=refit)
    with np.load(source) as a:
        goal = int(a["goal_mm"])
        if str(a.get("knee_model", "legacy")) != model_id():
            raise ValueError("knee model mismatch")
        if str(a["reason"]) != "recovered":
            raise ValueError("failed plan")
        u = a["u"]
        expected = a["qpos"]
        names = a["names"]
        stance = str(a.get("stance", "native"))
    t = setup(goal, stance)
    try:
        np.testing.assert_array_equal(names, t.env.session.names)
        path = out / "verified.npz"
        if not refit:
            result = simulate(t, u, out / "candidate.npz")
            print(json.dumps(result), flush=True)
            if result["reason"] != "recovered" or result["lock"] < 50:
                raise ValueError("failed verification")
        with np.load(path if refit else out / "candidate.npz") as data:
            if (
                data["reason"] != "recovered"
                or data["lock"] < 50
                or data["stance"] != stance
                or data["goal_mm"] != goal
                or data["contact"] != "mesh-normal-v2"
            ):
                raise ValueError("not verified")
            np.testing.assert_array_equal(data["u"], u)
            np.testing.assert_array_equal(data["qpos"], expected)
            if model_id().startswith("lai140-glmax2-"):
                import mujoco as mj
                from web_calibration import validate_glute

                validate_glute(t.env.m, mj.MjData(t.env.m), expected)
            rows = torch.from_numpy(data["x"])
            target = torch.from_numpy(data["u"]).double()
        if not refit:
            (out / "candidate.npz").replace(path)
        if verify_only:
            return
        policy = (Student if ridge else Interpolant)(Frozen(t), rows)
        err = policy.fit(rows, target)
        print("rmse", err, flush=True)
        torch.save(policy.state_dict(), out / "bc.pt")
        policy.load_state_dict(torch.load(out / "bc.pt", weights_only=True))
        print(json.dumps(evaluate(t, policy, out / "bc.npz")), flush=True)
    finally:
        t.env.close()


def challenge(out, force):
    from dip_evaluate import TorsoPulse

    with np.load(out / "verified.npz") as data:
        rows = torch.from_numpy(data["x"])
        goal = int(data["goal_mm"])
        stance = str(data["stance"])
    t = setup(goal, stance)
    try:
        p = Interpolant(Frozen(t), rows)
        p.load_state_dict(torch.load(out / "bc.pt", weights_only=True))
        ep = begin(t)
        pulse = TorsoPulse(force, 310)
        t.env.session.live.knee.test_push = pulse
        _, reason = ep.take(p, 300)
        print(
            json.dumps(
                dict(
                    impulse=float(pulse.impulse),
                    **ep.report(reason, out / f"pulse-{force}.npz"),
                )
            ),
            flush=True,
        )
    finally:
        t.env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--ridge", action="store_true")
    parser.add_argument("--pulse", type=int, choices=[-3, 3])
    args = vars(parser.parse_args())
    pulse = args.pop("pulse")
    if pulse:
        challenge(args["out"], pulse)
    else:
        train(**args)
