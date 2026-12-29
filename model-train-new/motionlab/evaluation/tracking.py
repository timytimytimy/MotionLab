"""Deterministic per-clip assessment from standing, independent of PPO sampling."""

import numpy as np
import torch
from motionlab.body.spine import relative
from motionlab.evaluation.phase_starts import Start, first_limits
from motionlab.evaluation.atg_preview import TRACK
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.tasks.atg_preview import DEPTH_MM
from motionlab.tasks.squat import credit, strict_terminal
from motionlab.tasks.tracking import Clock, Targets, observe


@torch.no_grad()
def assess(actor, m, ref, *, show_goal=True):
    """One native double lane. No noise, curriculum, hidden prior or value network."""
    if actor.center.device.type != "cpu":
        raise ValueError("Load the evaluation actor on CPU")
    world = NativeWorld(m, 1, 1, trace_limits=True)
    try:
        reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
        stride = actor.history_stride
        clock = Clock(40 // stride, stride != 1)
        plan = Targets(
            world,
            [ref],
            [Start(0, 0, 0, ref.standing)],
            ref.steps * stride,
            clock=clock,
        )
        weight = torch.tensor([-m.opt.gravity[2] * m.body_subtreemass[1]])
        x = reader.reset(plan.initial, plan.origin, plan.feet)
        context = actor.context(plan.condition, actor.select(plan.standing))
        memory = None
        peak = torch.zeros(1, dtype=torch.float64)
        score = []
        depth = 0.0
        contact = None
        failed = ""
        limit_deg = None
        detail = first_limits(m, world.idx, np.empty((0, len(world.idx))))
        peak_spine = 0.0
        pair = [m.tendon("thigh_calf_" + s).id for s in "rl"]
        lo, hi = m.jnt_range[world.idx].T
        for t in range(plan.horizon):
            body = reader.observe(first=t == 0)
            actual = observe(body, plan.origin, plan.neutral, peak)
            peak = actual.peak
            target = plan.tokens(actual, body, t, weight, show_goal)
            ctx = actor.tracking(context, target)
            _, u, memory, _ = actor.advance(actor.select(x), ctx, memory)
            for _ in range(clock.ticks):
                x, metrics = world.step(u.double())
                score.append(metrics)
                d = world.ds[0]
                cosine = (np.trace(relative(d) @ ref.spine.T) - 1.0) * 0.5
                peak_spine = max(
                    peak_spine, float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))
                )
                if strict_terminal(metrics).item():
                    if metrics[0, 8] < 0:
                        q = world.joint_trace[0].numpy()
                        errors = np.minimum(q - lo, hi - q)
                        tick, j = np.argwhere(errors < 0)[0]
                        failed = m.joint(world.idx[j]).name
                        detail = first_limits(
                            m, world.idx, np.rad2deg(errors), 10 * (len(score) - 1)
                        )
                        limit_deg = float(-np.rad2deg(errors[tick, j]))
                    else:
                        failed = "support or balance"
                    break
                if metrics[0, 2].item() > depth:
                    depth = metrics[0, 2].item()
                    contact = float(
                        (
                            1000 * (m.tendon_lengthspring[pair, 0] - d.ten_length[pair])
                        ).min()
                    )
            if failed:
                break
        complete = not failed and len(score) == 4 * ref.steps
        returned = bilateral = hit = False
        if complete:
            result = credit(torch.stack(score), DEPTH_MM[0])
            returned = bool(result["returned"][0])
            bilateral = bool(result["bilateral"][0])
            hit = bool(result["hit"][0]) and contact is not None and contact > 0
        row = ref.row
        return dict(
            slot=row["case"]["slot"],
            split=row["case"]["split"],
            with_goal=show_goal,
            reference_mm=row["metrics"]["depth_mm"],
            ticks=len(score),
            expected=4 * ref.steps,
            valid_ticks=len(score) - int(bool(failed)),
            failure=failed,
            excess_deg=limit_deg,
            **detail,
            depth_mm=depth,
            spine_deg=peak_spine,
            compression_at_peak_mm=contact,
            full_period=complete,
            returned=returned,
            both_hips_below=bilateral,
            historic_atg=hit,
        )
    finally:
        world.close()
