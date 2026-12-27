"""Replay the complete KIT teacher through the 438-channel physical interface."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch
from body_rollout import Body
from compat_feedback import Compatible
from live_feedback import quat_to_mat
from rib_backward import DiscreteTrial
from w0_imagine import StepCtx, TrackingHeads, restore


def human(data, br):
    q = data["qpos"]
    n = len(q)
    if q.shape != (n, br.m.nq) or not np.isclose(float(data["dt"]), 0.01):
        raise ValueError("expected 100 Hz reconstruction")
    v = np.empty((n, br.m.nv))
    for i in range(n):
        a, b = max(i - 1, 0), min(i + 1, n - 1)
        mj.mj_differentiatePos(br.m, v[i], (b - a) * 0.01, q[a], q[b])
    kin = br.feedback.kin
    x, y = torch.Tensor(q), torch.Tensor(v)
    rot = quat_to_mat(x[:, 3:7])
    pos, speed = br.ind
    state = (
        x[:, :3],
        rot @ kin.R_off,
        y[:, :3],
        (rot @ y[:, 3:6, None]).squeeze(-1),
        x[:, pos],
        y[:, speed],
    )
    p, R, V, W = kin.forward(*state)
    motion = SimpleNamespace(
        root_p=state[0],
        root_R=state[1],
        root_v=state[2],
        root_w=state[3],
        q=state[4],
        qd=state[5],
        body_p=p,
        body_R=R,
        body_v=V,
        body_w=W,
        clip_id=torch.zeros(n, dtype=torch.long),
        clip_start=torch.tensor([0]),
        clip_end=torch.tensor([n - 1]),
        clip_len=torch.tensor([n]),
    )
    heads = TrackingHeads(kin, motion, br.feedback.geo)
    goals = heads.goal(StepCtx(state, torch.arange(n), None))
    if goals.shape != (n, 277) or not torch.isfinite(goals).all():
        raise ValueError("goal")
    return goals, state


def open_body(ms=0.5, *, stance=None):
    env = DiscreteTrial(task="dip", posture="girdle", ms=ms, horizon=300, stance=stance)
    env.reset(seed=7)
    _, pi, _, _ = restore(Path(os.environ["W0_WEIGHTS"]))
    br = Compatible(
        env.session,
        Body(Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"], "chart"),
        pi,
    )
    return env, br, pi.eval()


def read(env, br, *, saved_touch=None):
    s = env.session
    d = s.live.boundary[1]
    live = {
        "qpos": d.qpos.copy(),
        "qvel": d.qvel.copy(),
        "activation": s.live.drive.history[-1].copy(),
    }
    projected, measured, local = br.read(s, live, env.last, saved_touch=saved_touch)
    if hasattr(br.b.ex, "web_ratio"):
        br.measured = torch.cat(measured, -1)
    return torch.cat(projected, -1), *local


def merge(pi, br, x, goal, hand, shoulder):
    shared = pi(x, goal)
    actor = br.actor
    return torch.cat(
        (shared, actor.hand(hand).sigmoid(), actor.shoulder(shoulder).sigmoid()), 1
    )[:, actor.order]


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    env, br, pi = open_body()
    data = np.load(a.data)
    goals, _state = human(data, br)
    depth = float(data["com"][0, 2] - data["com"][:, 2].min())
    env.goal = depth
    print("reference", len(goals), depth, flush=True)
    rows = []
    for t in range(env.horizon):
        x, h, s = read(env, br)
        g = goals[min(t, len(goals) - 1)][None]
        u = merge(pi, br, x, g, h, s)
        if t == 0:
            z = pi.enc(pi.goal_norm(g)).tanh()
            torch.testing.assert_close(u, br.actor.decode(x, z, h, s))
        _, _, end, cut, info = env.step(u[0].double().numpy() - env.bias)
        rows.append(
            [
                t + 1,
                info["valid_transition"],
                (env.z0 - env.com[2]) * 1000,
                int(((u < 0.001) | (u > 0.999)).sum()),
            ]
        )
        if end or cut:
            break
    print(info["reason"], info.get("failure"), rows[-1], flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "teacher.json").write_text(
        json.dumps(
            {"trace": rows, "reason": info["reason"], "success": bool(info["success"])}
        )
    )
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    run(p.parse_args())
