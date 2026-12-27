"""No private assets needed for differentiability and reward direction tests."""

import unittest

import torch
from super_squat_reward import task_score


def score(
    depth=0.15, target=0.15, speed=0.35, command=0.35, offset=0.0, load=(350.0, 350.0)
):
    return task_score(
        *(torch.tensor([v]) for v in (depth, target, speed, command)),
        torch.full((1, 4, 3), offset),
        torch.tensor([load]),
    ).item()


class RewardTest(unittest.TestCase):
    def test_descent_and_recovery(self):
        for direction in (0.35, -0.35):
            expected = score(speed=direction, command=direction)
            self.assertGreater(expected, score(speed=-direction, command=direction))
            self.assertGreater(expected, score(speed=0.0, command=direction))
            self.assertGreater(
                expected, score(depth=0.0, speed=direction, command=direction)
            )

    def test_bottom_and_feet(self):
        self.assertGreater(score(command=0.0, speed=0.0), score(command=0.0, speed=0.7))
        self.assertGreater(score(), score(offset=0.1))
        self.assertGreater(score(), score(load=(0.0, 700.0)))
        self.assertGreater(score(), score(load=(0.0, 0.0)))

    def test_finite_gradients(self):
        x = torch.tensor([0.0, 0.10, 0.16], requires_grad=True)
        v = torch.tensor([0.0, 0.1, -0.7], requires_grad=True)
        feet = torch.zeros((3, 4, 3), requires_grad=True)
        loads = torch.tensor(
            [[0.0, 0.0], [110.0, 520.0], [12.0, 0.0]], requires_grad=True
        )
        r = task_score(
            x,
            torch.tensor([0.0, 0.13, 0.18]),
            v,
            torch.tensor([0.0, 0.35, -0.33]),
            feet,
            loads,
        )
        self.assertTrue(((0 <= r) & (r <= 1)).all())
        r.sum().backward()
        for a in (x, v, feet, loads):
            self.assertTrue(torch.isfinite(a.grad).all())
        self.assertGreater(v.grad[1].item(), 0.0)
