"""Replay old body observations without a MotionLib handle in the student path."""

import os
import sys
from pathlib import Path

import torch
from body_session import Session
from command_actor import Actor
from native_report import save
from w0_imagine import (
    BODIES,
    TERMS,
    MotionLib,
    MuscleGeometry,
    Native,
    SkeletonKinematics,
    StepCtx,
    TrackingHeads,
    fixture,
    restore,
)


class Feedback:
    __slots__ = ("geo", "kin")
    fk = TrackingHeads.fk
    sites = TrackingHeads.sites
    joints = TrackingHeads.joints
    muscles = TrackingHeads.muscles
    pelvis = TrackingHeads.pelvis

    def __init__(self, kin, geo):
        self.kin = kin
        self.geo = geo

    def read(self, state, previous):
        ctx = StepCtx(state, None, previous)
        return torch.cat([getattr(TrackingHeads, k)(self, ctx) for k in TERMS], -1)


def setup(weights, folder, lib, *, extended=False):
    torch.set_num_threads(1)
    torch.manual_seed(59)
    _, pi, _, _ = restore(weights)
    m = fixture(False).compile()
    kin = SkeletonKinematics(BODIES, "cpu", m)
    feedback = Feedback(kin, MuscleGeometry(m, "cpu"))
    s = Session(folder, lib, 1, 1, squat=True, include_levator=extended)
    s.reset()
    names = list(s.names)
    s.close()
    old = [m.actuator(i).name for i in range(m.nu)]
    shoulder = names[416:]
    hand = [n for n in names[:416] if n not in old]
    actor = Actor(pi, old, names, hand, shoulder)
    ids = [names.index(n) for n in old]
    return m, feedback, pi, actor, ids


def run(weights, folder, lib, files, *, extended=False):
    m, feedback, pi, actor, ids = setup(weights, folder, lib, extended=extended)
    if len(files) != 5 or len(set(files)) != 5:
        raise ValueError("development set")
    kin = feedback.kin
    motion = MotionLib(files, kin, 0.01, "cpu")
    heads = TrackingHeads(kin, motion, feedback.geo)
    idx = motion.clip_start
    if min(motion.clip_len) < 101:
        raise ValueError("short")
    state = motion.ref_state(idx)
    state = state[:4] + (state[4].clamp(kin.q_lo, kin.q_hi), state[5])
    m.opt.iterations = 100
    m.opt.ls_iterations = 50
    sim = Native(m, kin, state)
    a = torch.zeros(len(files), 354)
    state = state + (torch.zeros_like(a), sim.read()[-1])
    request = torch.tensor([[1.0, 0.0, 0.0]]).expand(len(files), 3)
    others = [j for j in range(len(actor.names)) if j not in ids]
    with torch.no_grad():
        for i in range(100):
            ctx = StepCtx(state, idx + i, a)
            obs = torch.cat([getattr(heads, k)(ctx) for k in TERMS], -1)
            body = feedback.read(state, a)
            torch.testing.assert_close(body, obs, atol=0, rtol=0)
            goal = heads.goal(ctx)
            z = pi.enc(pi.goal_norm(goal)).tanh()
            u = pi(obs, goal)
            hand = torch.randn(len(files), 204)
            shoulder = torch.randn(len(files), actor.shoulder_width)
            out = actor.decode(body, z, hand, shoulder)
            err = (out[:, ids] - u).abs().max()
            new = (out[:, others] - 0.1).abs().max()
            if err > 1e-5 or new > 1e-6:
                raise ValueError("mapping")
            if i in (0, 9, 49, 99):
                student = actor(body, request, hand, shoulder)
                altered = StepCtx(state, idx + i + 1, a)
                shifted = heads.goal(altered)
                control = (pi(obs, shifted) - u).abs().max()
                again = actor(feedback.read(state, a), request, hand, shoulder)
                torch.testing.assert_close(student, again, atol=0, rtol=0)
                yield {
                    "step": i + 1,
                    "rows": len(files),
                    "shared_error": float(err),
                    "new_error": float(new),
                    "teacher_shift": float(control),
                    "student_shift": float((student - again).abs().max()),
                    "naive_prefix": float((out[:, :354] - u).abs().max()),
                }
            a = u
            state = sim.step(a)


if __name__ == "__main__":
    save(
        Path(sys.argv[1]),
        "command",
        list(
            run(
                Path(os.environ["W0_WEIGHTS"]),
                Path(os.environ["TSM_DIR"]),
                os.environ["DN_PROBE"],
                os.environ["KIT_DEV_FILES"].split(":"),
                extended="--extended" in sys.argv[2:],
            )
        ),
    )
