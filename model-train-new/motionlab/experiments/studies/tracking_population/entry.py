"""Counterfactual measurements of the first action. Never supply actions to a learner."""

from dataclasses import dataclass

import numpy as np
import torch

from motionlab.evaluation.atg_preview import TRACK
from motionlab.evaluation.phase_starts import Start
from motionlab.infra.landmarks import Landmarks
from motionlab.infra.native import NativeWorld
from motionlab.tasks.squat import (
    control_intact,
    limit_scales,
    recovered_ticks,
    strict_terminal,
)
from motionlab.tasks.tracking import Targets, observe
from motionlab.tasks.tracking_rules import TrackingRules, imitation
from motionlab.training.tracking_rollout import rollout

from .collect import check, number

KNEES = ("knee_angle_r", "knee_angle_l")


def first_event(clearance):
    """Elapsed samples, not an interpolation of the crossing. None means right censored."""
    values = np.asarray(clearance)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected one finite margin per 2 ms substep")
    over = np.flatnonzero(values < 0)
    if not len(over):
        return None, None, 0, 0.0
    i = int(over[0])
    back = np.flatnonzero(values[i:] >= 0)
    j = i + int(back[0]) if len(back) else len(values)
    return (
        2 * (i + 1),
        2 * (j + 1) if len(back) else None,
        2 * (j - i),
        float(-values[i:j].min()),
    )


@dataclass
class History:
    margins: torch.Tensor
    knees: torch.Tensor
    torque: np.ndarray
    scores: torch.Tensor


class JointTrace(NativeWorld):
    """Only observe the existing native world, including the 2 ms internal steps."""

    def __init__(self, model, n):
        super().__init__(model, n, min(n, 4), trace_limits=True)
        self.blocks = []
        self.lo, self.hi = torch.from_numpy(model.jnt_range[self.idx].T)
        self.knee_col = [list(self.idx).index(model.joint(k).id) for k in KNEES]
        self.dofs = [int(model.joint(k).dofadr[0]) for k in KNEES]
        check(
            model.opt.timestep == 0.002 and model.na == model.nu == 354,
            "Unexpected body",
        )

    def start(self, initial):
        self.blocks.clear()
        return super().start(initial)

    def step(self, u, *, active=None):
        x, y = super().step(u, active=active)
        q = self.joint_trace
        margin = torch.rad2deg(torch.minimum(q - self.lo, self.hi - q).amin(-1))
        torch.testing.assert_close(y[:, 8], margin.amin(-1), rtol=1e-11, atol=1e-11)
        angles = torch.rad2deg(q[:, :, self.knee_col])
        # NativeWorld runs mj_forward at the end of every 10 ms tick.
        force = np.stack([d.qfrc_actuator[self.dofs] for d in self.ds])
        self.blocks.append((margin, angles, force, y))
        return x, y

    def history(self):
        margins, knees, torques, readings = zip(*self.blocks, strict=True)
        return History(
            torch.stack(margins),
            torch.stack(knees),
            np.stack(torques),
            torch.stack(readings),
        )


def audit_history(hist, model):
    """A retrospective tag. Nothing here changes rollout termination or rewards."""
    intact = control_intact(hist.scores)
    width, max_steps = limit_scales(model)
    recovered = recovered_ticks(hist.margins, intact, width, max_steps)
    failures = strict_terminal(hist.scores)
    retrospective = failures & ~recovered
    for i in range(failures.size(1)):
        margin = hist.margins[:, i].flatten().numpy()
        knees = hist.knees[:, i].reshape(-1, 2).numpy()
        t0, back, duration, worst = first_event(margin)
        hit = np.flatnonzero(failures[:, i].numpy())
        other = np.flatnonzero(~intact[:, i].numpy())
        nonmicro = np.flatnonzero(retrospective[:, i].numpy())
        first_bad = int(hit[0]) if len(hit) else len(hist.scores)
        knee_event = first_event(knees.min(1))
        yield {
            "strict40": first_bad >= 4,
            "strict80": first_bad >= 8,
            "valid_ms": 10 * first_bad,
            "first_limit_ms": t0,
            "all_in_range_ms": back,
            "observed_over_ms": duration,
            "first_peak_deg": worst,
            "knee_first_ms": knee_event[0],
            "knees_back_ms": knee_event[1],
            "knees_over_ms": knee_event[2],
            "knee_peak_deg": knee_event[3],
            "first_micro": bool(t0 and back and recovered[(t0 - 1) // 10, i]),
            "recovery40": len(hist.scores) >= 4
            and not bool(retrospective[:4, i].any()),
            "recovery_valid_ms": 10
            * (int(nonmicro[0]) if len(nonmicro) else len(hist.scores)),
            "first_other_ms": 10 * (int(other[0]) + 1) if len(other) else None,
            "peak40_deg": float(max(0, -margin[:20].min())),
            "mean_knee10": float(knees[4].mean()),
            "mean_knee20": float(knees[9].mean()),
            "mean_knee40": float(knees[19].mean()),
            "mean_actuator10_nm": float(hist.torque[0, i].mean()),
            "knee40_min_deg": float(knees[19].min()),
            "min_load40_N": float(hist.scores[:4, i, 10].min()),
            "peak40_drop_mm": max(0.0, float(hist.scores[:4, i, 2].max())),
        }


def inputs(world, ref, states, horizon):
    reader = Landmarks(world, TRACK, ("sacrum", "lumbar1"))
    plan = Targets(
        world, [ref], [Start(0, 0, 0, x) for x in states], horizon, subframes=True
    )
    return reader, plan


@torch.no_grad()
def closed(policy, model, ref, zero):
    world = JointTrace(model, 1)
    try:
        reader, plan = inputs(world, ref, [ref.standing], ref.steps)
        weight = torch.tensor(
            [-model.opt.gravity[2] * model.body_subtreemass[1]], dtype=world.dtype
        )
        ep = rollout(
            policy, reader, plan, weight, rules=TrackingRules(zero, True, True)
        )
        b = ep.batch
        check(
            b.duration[0, 0] == 1 and b.terminal[-1, 0], "Censored first action or end"
        )
        n = int(b.duration.sum() * 4)
        check(n == len(world.blocks), "Unexpected padded segment")
        hist = world.history()
        row = next(audit_history(hist, model))
        row.update(
            end_ms=n * 10,
            first_score=float(b.reward[0, 0]),
            score_sum=float(b.reward.sum()),
            peak_drop_mm=max(0.0, float(ep.metrics[:, 0, 2].max())),
            first_error_mm=float(ep.distances[0, 0]) * 1000,
            max_excess_deg=max(0.0, float(-hist.margins.min())),
            final_margin_deg=float(hist.margins[-1, 0, -1]),
        )
        return b.issued[0, 0].double().numpy().copy(), row, hist
    finally:
        world.close()


def commands(standing, net_zero, net_recruit, seed):
    """Fixed one-off inputs for measurement only, never a running controller."""
    anchor = np.array(standing)
    base = np.array(net_zero)
    uniform = np.ones_like(base)
    matched = base * anchor.mean() / base.mean()
    check(matched.max() <= 1.0, "Matched intensity would saturate")
    probes = {
        "net_zero": base,
        "net_recruit": net_recruit,
        "screen": anchor,
        "off": uniform * 0,
        "flat10": uniform * 0.1,
        "flat50": uniform * 0.5,
        "flat_equal": uniform * anchor.mean(),
        "net_equal": matched,
    }
    rng = np.random.default_rng(seed)
    for j in range(8):
        probes[f"permuted{j}"] = rng.permutation(anchor)
    for j in (5, 10, 20, 30, 40, 50, 60, 70, 80, 90):
        probes[f"mix{j:02}"] = anchor + (base - anchor) * (j / 100)
    return probes


@torch.no_grad()
def controlled(model, ref, probes):
    names = list(probes)
    held = np.stack(list(probes.values()))
    check(
        np.isfinite(held).all() and held.min() >= 0 and held.max() <= 1,
        "Illegal excitation",
    )
    command = torch.tensor(np.tile(held, (2, 1)), dtype=torch.double)
    n = len(probes)
    world = JointTrace(model, 2 * n)
    try:
        zero = ref.standing.copy()
        zero[-model.na :] = 0
        a = ref.standing[-model.na :]
        reader, plan = inputs(world, ref, [zero] * n + [ref.standing] * n, 2)
        reader.reset(plan.initial, plan.origin, plan.feet)
        for _ in range(4):
            x, _ = world.step(command)
        actual = observe(reader.observe(), plan.origin, plan.neutral, plan.at(0).peak)
        score = imitation(actual, plan.at(1), x, command)
        for _ in range(4):
            world.step(command)
        history = world.history()
        for i, row in enumerate(audit_history(history, model)):
            action = held[i % n]
            yield number(
                {
                    "initial": "zero" if i < n else "recruit",
                    "probe": names[i % n],
                    "mean_excitation": float(action.mean()),
                    "rms_to_screen": float(np.sqrt(np.mean((action - a) ** 2))),
                    "first_score": float(score[i]),
                    **row,
                }
            )
    finally:
        world.close()
