"""Locked KIT CPU preflight, no learning or simulator success claims."""

import json
import sys
from pathlib import Path

import torch
from body_cpu import fixture
from muscle_supermimic.tasks.tracking.mdp.heads import StepCtx, TrackingHeads
from muscle_supermimic.tasks.tracking.mdp.kinematics import SkeletonKinematics
from muscle_supermimic.tasks.tracking.mdp.motion import MotionLib
from muscle_supermimic.tasks.tracking.mdp.muscle import MuscleActivation
from muscle_supermimic.tasks.tracking.mdp.muscle_geometry import MuscleGeometry
from w0_native import Native
from w0_weights import restore

# Model interface order from d629c12 tracking_env_cfg and myofullbody/env_cfgs.
BODIES = (
    "pelvis",
    "lumbar1",
    "head",
    "humerus_l",
    "ulna_l",
    "lunate_l",
    "humerus_r",
    "ulna_r",
    "lunate_r",
    "femur_l",
    "tibia_l",
    "talus_l",
    "toes_l",
    "femur_r",
    "tibia_r",
    "talus_r",
    "toes_r",
)
TERMS = (
    "root_pos",
    "joint_pos",
    "root_vel",
    "joint_vel",
    "muscle_length",
    "muscle_velocity",
    "muscle_force",
    "muscle_excitation",
    "muscle_activation",
    "touch",
    "site_rpos",
    "site_rangles",
    "site_rvel",
)


@torch.no_grad()
def probe(weights, files, physical=False, zero=False, *, inspect_action=None):
    torch.set_num_threads(1)
    wm, pi, critic, _ = restore(Path(weights))
    m = fixture(False).compile()
    kin = SkeletonKinematics(BODIES, "cpu", m)
    motion = MotionLib(files, kin, 0.01, "cpu")
    heads = TrackingHeads(kin, motion, MuscleGeometry(m, "cpu"))
    dyn = MuscleActivation(m, 5, 0.002, "cpu")
    start = motion.clip_start
    if (motion.clip_len < 101).any():
        raise ValueError("lookahead incomplete")
    state = motion.ref_state(start)
    state = state[:4] + (state[4].clamp(kin.q_lo, kin.q_hi), state[5])
    m.opt.iterations = 100
    m.opt.ls_iterations = 50
    sim = Native(m, kin, state)
    a = torch.zeros(len(files), 354)
    act = torch.zeros_like(a)
    touch = sim.read()[-1]
    for step in range(100):
        ctx = StepCtx(state + (act, touch), start + step, a)
        obs = torch.cat([getattr(heads, k)(ctx) for k in TERMS], -1)
        goal = heads.goal(ctx)
        a = torch.zeros_like(a) if zero else pi(obs, goal)
        if inspect_action is not None:
            inspect_action(pi, obs, goal, a)
        value = critic(torch.cat([obs, goal, heads.critic_extras(ctx)], -1))
        nxt, _ = dyn.step(act, a)
        state, pred = wm.step(state, act, nxt)
        act = nxt
        touch = wm.touch(pred)
        mismatch = None
        if physical:
            actual = sim.step(a)
            if not torch.allclose(actual[6], nxt, atol=2e-6, rtol=1e-5):
                raise ValueError("activation mismatch")
            mismatch = float(
                (kin.forward(*state)[0] - kin.forward(*actual[:6])[0])
                .norm(dim=-1)
                .mean()
                * 1000
            )
            state, act, touch = actual[:6], actual[6], actual[7]
        if not all(
            torch.isfinite(t).all() for t in (obs, goal, a, value, act, touch, *state)
        ):
            raise ValueError(f"nonfinite step {step}")
        if (a < 0).any() or (a > 1).any():
            raise ValueError("excitation out of range")
        if step + 1 in (1, 5, 10, 20, 50, 100):
            xyz = kin.forward(*state)[0]
            projected = None
            if physical:
                direct = sim.positions(BODIES)
                projected = float((direct - xyz).norm(dim=-1).max() * 1000)
                xyz = direct
            error = (xyz - motion.body_p[start + step + 1]).norm(dim=-1) * 1000
            yield (
                xyz.clone(),
                dict(
                    zero=zero,
                    max_projection_mm=projected,
                    physical=physical,
                    one_step_mm=mismatch,
                    step=step + 1,
                    mean_mm=error.mean().item(),
                    peak_mm=error.max().item(),
                    max_action=a.max().item(),
                    mean_action=a.mean().item(),
                    max_activation=act.max().item(),
                ),
            )


def compare(weights, files):
    if not files or len(files) != len(set(files)):
        raise ValueError("missing or duplicate files")
    runs = [
        list(probe(weights, files, physical, zero))
        for physical, zero in [(True, False), (False, False), (True, True)]
    ]
    for real, imag, base in zip(*runs, strict=True):
        if not real[1]["step"] == imag[1]["step"] == base[1]["step"]:
            raise ValueError("alignment")
        difference = (real[0] - imag[0]).norm(dim=-1) * 1000
        yield dict(
            step=real[1]["step"],
            paired_mean_mm=difference.mean().item(),
            paired_peak_mm=difference.max().item(),
            physical=real[1],
            imagined=imag[1],
            unexcited=base[1],
        )


if __name__ == "__main__":
    print(json.dumps(list(compare(sys.argv[1], sys.argv[2:])), allow_nan=False))
