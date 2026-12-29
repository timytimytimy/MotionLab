"""Optional tracking decisions for the training environment only.

The eight target points and the raw-coordinate error reductions correspond to
KINESIS Legs+Back's public env_im preset. Never change the model's limits or
the strict, single-body physical certification.
"""

from dataclasses import dataclass

import torch

from motionlab.tasks.squat import strict_terminal


def distances(after, goal):
    delta = after.points - goal.points
    return torch.linalg.vector_norm(delta, dim=-1).amax(-1)


def imitation(after, goal, state, command):
    """Direct actuator mode. Command is held over the integration interval."""
    position = (after.points - goal.points).square().mean((-2, -1))
    velocity = (after.velocity - goal.velocity).square().mean((-2, -1))
    w, x, y, z = state[:, 3:7].unbind(-1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - x * z)).clamp(-1, 1))
    energy = command.abs().sum(-1) + torch.linalg.vector_norm(command, dim=-1)
    return (
        0.6 * torch.exp(-200 * position)
        + 0.2 * torch.exp(-5 * velocity)
        + 0.1 * torch.exp(-3 * (roll.square() + pitch.square()))
        + 0.1 * torch.exp(-0.05 * energy)
    )


def safe_substeps(world, metrics):
    """Count intact 2 ms samples inside this 10 ms measurement.

    Only joint and contact readings exist at 500 Hz. The remaining strict
    conditions are available at the end of the measurement. Inactive lanes
    are masked by outcome(). No extra integration or new safety threshold.
    """
    if world.joint_trace is None:
        raise ValueError("Prefix scoring needs native 2 ms measurements")
    limits = torch.as_tensor(world.m.jnt_range[world.idx])
    q = world.joint_trace
    loads = torch.as_tensor(world.loads)
    good = ((q >= limits[:, 0]) & (q <= limits[:, 1])).all(-1)
    good &= (loads[..., :2] > 0).all(-1) & (loads[..., 2] < 1)
    good[:, -1] &= ~strict_terminal(metrics)
    return good.int().cumprod(1).sum(1)


def onset_severity(world, metrics, intact):
    """Use the very same 2 ms sample as the clock for joint/contact failures.

    A 10 ms minimum can refer to up to four *later* samples. The current
    world's trace is overwritten on the next tick, so gather it immediately.
    Balance, drift and head height are only known at the 10 ms boundary.
    """
    trace = world.joint_trace
    lane = torch.arange(len(intact), device=intact.device)
    index = intact.clamp_max(trace.size(1) - 1)
    q = trace[lane, index]
    limits = torch.as_tensor(world.m.jnt_range[world.idx])
    margin = torch.minimum(q - limits[:, 0], limits[:, 1] - q).amin(-1)
    violation = torch.rad2deg((-margin).clamp_min(0))
    load = torch.as_tensor(world.loads)[lane, index]
    lost = (load[:, :2] <= 0).any(-1) | (load[:, 2] >= 1)
    lost |= (index == trace.size(1) - 1) & (metrics[:, 9] < 0.7)
    return torch.where(lost, 1.0, violation / (1 + violation))


def progress_credit(
    readings, steps, fit, failed, weight, *, continuous=False, onset=None
):
    """Reward safe movement towards the goal, without a bonus for low effort.

    A failed command is ranked by intact time and the first failed window's
    severity. Never credit an accidental recovery later in the same command.
    """
    bad = strict_terminal(readings)
    safe_windows = (~bad).int().cumprod(0).sum(0)
    row = safe_windows.clamp_max(len(readings) - 1)
    lane = torch.arange(len(row), device=row.device)
    first = readings[row, lane]
    intact = (5 * row + steps[row, lane]) / (5.0 * len(readings))
    if onset is None:
        severity = (-first[:, 8]).clamp_min(0)
        severity = severity / (1 + severity)
        severity = torch.where(
            (first[:, 10] <= 0) | (first[:, 11] >= 1) | (first[:, 9] < 0.7),
            1.0,
            severity,
        )
    else:
        if onset.shape != steps.shape:
            raise ValueError("Missing first-event observations")
        severity = onset[row, lane]
    time_credit = 0.75
    loss = -0.05 - time_credit * (1 - intact) - 0.2 * severity
    # Foot displacement uses the same unit (mm) as the strict foot test.
    planted = torch.exp(-(readings[:, :, 3].amax(0) / 30).square())
    contact = (readings[:, :, 10].mean(0) / (0.15 * weight)).clamp(0, 1)
    move = fit.motion.clamp_min(0)
    score = fit.quality * (0.20 + 0.65 * move + 0.15 * planted * contact)
    score = score + 0.25 * fit.motion.clamp_max(0)
    if continuous:
        # A full decision earns the same time credit as its 20 substeps.
        # Otherwise failing just after a boundary resets the entire penalty.
        score = score + time_credit
    return torch.where(failed | bad.any(0), loss, score)


@dataclass(frozen=True)
class TrackingRules:
    zero: bool = False
    marker_stop: bool = False
    terminal_score: bool = False
    prefix_stop: bool = False
    progress: bool = False
    continuous: bool = False
    onset: bool = False

    def initial(self, state, muscles):
        if not self.zero:
            return state
        fresh = state.clone()
        fresh[..., -muscles:] = 0
        return fresh

    def tick_failure(self, metrics):
        if not (self.marker_stop or self.prefix_stop):
            return strict_terminal(metrics)
        # A fall or non-foot impact remains a hard stop. The native backend
        # separately rejects non-finite values, warnings and reset clocks.
        return (metrics[..., 9] < 0.7) | (metrics[..., 11] >= 1)

    def outcome(
        self,
        valid,
        readings,
        at_end,
        after,
        goal,
        state,
        command,
        fit,
        *,
        substeps=None,
        severity=None,
        weight=None,
    ):
        """Stop at the first hard failure or a large end-of-decision position error."""
        bad = self.tick_failure(readings)
        distance = distances(after, goal)
        if self.marker_stop or self.prefix_stop:
            bad[-1] |= distance > 0.15
        if self.prefix_stop:
            # Finish the already issued 40 ms action for budget parity, but
            # never let another decision or bootstrap follow its first breach.
            bad[-1] |= strict_terminal(readings).any(0)
        prefix = (~bad).int().cumprod(0).bool()
        failure = valid & bad.any(0)
        ticks = (prefix.sum(0) + 1).clamp_max(len(readings))
        # Only complete actions use the decision-end goal. A safety stop
        # partway through a period must be scored against its true time.
        if self.progress:
            if substeps is None or weight is None:
                raise ValueError("Missing support and substep credit inputs")
            if self.onset != (severity is not None):
                raise ValueError("First-event penalty mismatch")
            score = progress_credit(
                readings,
                substeps,
                fit,
                failure,
                weight,
                continuous=self.continuous,
                onset=severity,
            )
        elif self.terminal_score:
            score = imitation(after, goal, state, command)
        else:
            score = torch.where(failure, -1.0, fit.reward)
        if not torch.isfinite(score[valid]).all():
            raise FloatingPointError("Invalid tracking score")
        return (
            torch.where(valid, score, 0.0),
            valid * (ticks / 4.0),
            valid & (failure | at_end),
            failure,
            distance,
        )
