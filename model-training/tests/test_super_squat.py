"""Sampler invariants independent of the private models and checkpoints."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from super_squat_native import recovery
from super_squat_phases import PhaseSampler, assignments, phase_masks


def command():
    heights = torch.tensor([1.0, 0.7, 0.2, 0.0, 0.0, 0.4, 0.8, 1.0] * 3 + [1.0])
    z = torch.cat((heights, heights))
    bins = torch.arange(len(z)) // 5
    motion = SimpleNamespace(
        root_p=z[:, None].expand(-1, 3),
        num_frames=len(z),
        clip_start=torch.tensor([0, 25]),
        clip_len=torch.tensor([25, 25]),
        frame_bin=bins,
        num_bins=10,
    )
    return SimpleNamespace(
        motion=motion,
        reset_probs=lambda: torch.ones(10) / 10,
        write_reference_state=lambda ids, frames: None,
        start_bin=torch.zeros(40, dtype=torch.long),
    )


class PhaseTests(unittest.TestCase):
    def test_roles(self):
        for n in [20, 40, 100]:
            self.assertEqual(
                assignments(n, "cpu").bincount().tolist(),
                [k * (n // 20) for k in [4, 4, 5, 5, 2]],
            )
        with self.assertRaises(ValueError):
            assignments(24, "cpu")

    def test_direction_and_boundary(self):
        cmd = command()
        masks = phase_masks(cmd.motion)
        self.assertFalse(masks.sum(0).gt(1).any())
        self.assertEqual(masks[0].nonzero().flatten().tolist(), [0, 25])
        for k, idx in enumerate([0, 1, 2, 3, 5]):
            self.assertTrue(masks[k, idx])
        self.assertFalse(masks[:, 16:25].any())
        cmd.motion.root_p = torch.ones_like(cmd.motion.root_p)
        with self.assertRaises(ValueError):
            phase_masks(cmd.motion)

    def test_partial_reset_preserves_role_and_bin(self):
        cmd = command()
        sampler = PhaseSampler(cmd, 40)
        ids = torch.tensor([0, 5, 10, 17, 18, 21, 39])
        for _ in range(10):
            sampler.reset(ids)
            env, role, frame = sampler.events[-1].T
            self.assertTrue(torch.equal(env, ids))
            self.assertTrue(torch.equal(role, sampler.roles[ids]))
            self.assertTrue(sampler.mask[role, frame].all())
            self.assertTrue(
                torch.equal(cmd.start_bin[env], cmd.motion.frame_bin[frame])
            )

    def test_difficult_bins_conditioned_on_phase(self):
        cmd = command()
        cmd.reset_probs = lambda: torch.tensor([0.0] * 5 + [1.0] * 5)
        sampler = PhaseSampler(cmd, 20)
        sampler.reset(torch.arange(20))
        self.assertTrue((sampler.events[-1][:, 2] >= 25).all())

    def test_bottom_is_scored_separately(self):
        trace = {
            "period": 90,
            "metrics": np.zeros((90, 4)),
            "joints": np.zeros((90, 6)),
            "loads": np.zeros((90, 5, 3)),
        }
        trace["metrics"][:, 2] = -160
        trace["loads"][:, :, :2] = 300
        result = recovery(trace, 160, np.zeros(2))[0]
        self.assertTrue(result["recovered"])
        self.assertNotIn("passed", result)
        trace["loads"][1, 2, 0] = 0
        self.assertFalse(recovery(trace, 160, np.zeros(2))[0]["recovered"])
