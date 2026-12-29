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


@dataclass(frozen=True)
class TrackingRules:
    zero: bool = False
    marker_stop: bool = False
    terminal_score: bool = False

    def initial(self, state, muscles):
        if not self.zero:
            return state
        fresh = state.clone()
        fresh[..., -muscles:] = 0
        return fresh

    def tick_failure(self, metrics):
        if not self.marker_stop:
            return strict_terminal(metrics)
        # A fall or non-foot impact remains a hard stop. The native backend
        # separately rejects non-finite values, warnings and reset clocks.
        return (metrics[..., 9] < 0.7) | (metrics[..., 11] >= 1)

    def outcome(self, valid, readings, at_end, after, goal, state, command, fit):
        """Stop at the first hard failure or a large end-of-decision position error."""
        bad = self.tick_failure(readings)
        distance = distances(after, goal)
        if self.marker_stop:
            bad[-1] |= distance > 0.15
        prefix = (~bad).int().cumprod(0).bool()
        failure = valid & bad.any(0)
        ticks = (prefix.sum(0) + 1).clamp_max(len(readings))
        # Only complete actions use the decision-end goal. A safety stop
        # partway through a period must be scored against its true time.
        if self.terminal_score:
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
