"""Differentiable task reward shared by real and imagined MyoFullBody transitions."""

MIMIC_SHARE = 0.12
# MyoFullBody TRACKED_BODIES order. Link origins, not ground contact points.
FOOT_LINKS = (11, 12, 15, 16)


def task_score(drop, target, v_down, v_target, foot_offset, loads):
    """SI units. Smooth tracking kernels, not joint-angle targets or simulator limits."""
    # Bounded, graded support. The contact model may be imperfect, so keep
    # position gradients even when a touch sensor predicts zero.
    contact = (loads / (loads + 50.0)).prod(-1)
    drift = foot_offset.square().sum(-1).mean(-1)
    grounded = (0.5 + 0.5 * contact) / (1.0 + drift / 0.04**2)
    z = 1.0 / (1.0 + ((drop - target) / 0.07).square())
    speed = 1.0 / (1.0 + ((v_down - v_target) / 0.45).square())
    # Accrue credit in BOTH directions only while moving with the task.
    motion = (
        2.0
        * (v_down * v_target).clamp_min(0.0)
        / (v_down.square() + v_target.square() + 0.12**2)
    )
    # Depth and low speed jointly reward braking. At the top, a stationary
    # body gets no bottom credit. Recovery is earned along the ascent.
    deep = target.clamp_min(0.0) / (target.clamp_min(0.0) + 0.05)
    earned = drop.clamp_min(0.0) / (drop.clamp_min(0.0) + 0.05)
    brake = deep * earned * speed
    # Small continuous stability term supports stationary endpoints.
    return grounded * (
        0.10 * z * speed + 0.55 * motion * (0.35 + 0.65 * z) + 0.35 * z * brake
    )


def analytic_task(h, ctx):
    m = h.motion
    f = ctx.f
    start = m.clip_start[m.clip_id[f]]
    z0 = m.root_p[start, 2]
    offset = h.fk(ctx)[0][:, FOOT_LINKS] - m.body_p[start][:, FOOT_LINKS]
    loads = ctx.S[7].reshape(-1, 2, 2).sum(-1)
    return task_score(
        z0 - ctx.S[0][:, 2],
        z0 - m.root_p[f, 2],
        -ctx.S[2][:, 2],
        -m.root_v[f, 2],
        offset,
        loads,
    )


def physical_task(env, command_name):
    cmd = env.command_manager.get_term(command_name)
    return analytic_task(cmd.heads, cmd.transition_ctx())


physical_task.analytic = analytic_task


def configure(cfg):
    from mjlab.managers.reward_manager import RewardTermCfg
    from muscle_supermimic.tasks.tracking.config.myofullbody.env_cfgs import (
        TRACKED_BODIES,
    )

    names = cfg.commands["motion"].body_names
    if tuple(names) != tuple(TRACKED_BODIES) or tuple(names[i] for i in FOOT_LINKS) != (
        "talus_l",
        "toes_l",
        "talus_r",
        "toes_r",
    ):
        raise ValueError("unexpected body order")
    if "squat" in cfg.rewards:
        raise ValueError("already configured")
    total = sum(term.weight for term in cfg.rewards.values())
    for term in cfg.rewards.values():
        term.weight *= MIMIC_SHARE
    cfg.rewards["squat"] = RewardTermCfg(
        func=physical_task,
        weight=total * (1 - MIMIC_SHARE),
        params={"command_name": "motion"},
    )
