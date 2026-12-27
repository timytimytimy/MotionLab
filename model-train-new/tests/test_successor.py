"""Training may reuse a shared physical prefix, never reset between scored reps."""

import unittest
from pathlib import Path

import numpy as np
import torch

from command_replay import read_first
from conditional import code
from demonstrations import rollout, stand_state
from environment import PERIOD
from imitate import test as evaluate
from physics import model
from skill_policy import SkillPolicy
from successor import (
    collect,
    features,
    focus_layer,
    probe_design,
    progression_risk,
    reserve,
    responsive_directions,
    slope,
    stop_risk,
    training_goal,
)

ROOT = Path(__file__).resolve().parents[1] / "runs"
WEIGHT = ROOT / "depth-rl/group-fixed/policy.pt"


class RecoveryTest(unittest.TestCase):
    def test_matched_budget_and_directional_derivatives(self):
        for separate in (True, False):
            for paired in (True, False):
                basis, probes = probe_design(
                    np.random.default_rng(37), (3, 4), separate, paired
                )
                np.testing.assert_allclose(
                    basis @ basis.T, np.eye(len(basis)), atol=1e-13
                )
                if separate:
                    active = np.any(basis.reshape(-1, 3, 4) != 0, axis=2)
                    np.testing.assert_array_equal(active.sum(1), 1)
                    np.testing.assert_array_equal(active.sum(0), 2 if paired else 4)
                delta = 0.01 * probes @ basis
                self.assertEqual(delta.shape, (13, 12))
                np.testing.assert_array_equal(delta[0], 0)
                response = delta + (delta**2 if paired else 0)
                np.testing.assert_allclose(
                    slope(response.T, 0.01, paired), basis.T, atol=1e-13
                )

    def test_progression_estimate_extrapolates_both_directions_from_standing(self):
        start = np.radians([10, -5, 24])
        movement = np.radians([29, -28, 24])
        before = movement.copy()
        estimate = progression_risk(start, movement, -np.pi / 6, np.pi / 6, 1.2)
        np.testing.assert_allclose(estimate, [2.8, 2.6, -6])
        np.testing.assert_array_equal(movement, before)

    def test_neighbouring_windows_use_separate_progress_and_finish_at_centre(self):
        rng = np.random.default_rng(781)
        states = rng.normal(size=(57, 531))
        guard = rng.normal(size=(29, 531))
        sy = torch.eye(354, 2)
        pooled = features(guard, states, 130, sy, 4, 5.0, 3)
        reversed_windows = features(
            guard, states.reshape(3, 19, -1)[::-1].reshape(57, -1), 130, sy, 4, 5.0, 3
        )
        torch.testing.assert_close(pooled.embed, reversed_windows.embed)
        visits = [training_goal(130, 5, True, k, 12) for k in range(12)]
        self.assertEqual(visits, [130, 125, 135] * 3 + [130] * 3)
        with self.assertRaisesRegex(ValueError, "complete"):
            features(guard, states[:-1], 130, sy, 4, 5.0, 3)

    def test_state_dependent_probe_basis_prefers_the_unsaturated_muscle(self):
        activity = np.repeat(np.eye(2), 8, axis=0)
        delivered = 0.4 * activity
        basis = np.ones((2, 1)) / np.sqrt(2)
        q = responsive_directions(activity, delivered, basis)
        np.testing.assert_allclose(q[:, :, 0], np.array([[9, 1], [1, 9]]) / np.sqrt(82))
        shared = responsive_directions(activity, 0.1 + delivered, basis)
        np.testing.assert_allclose(shared, np.stack([basis, basis]))

    def test_local_training_projection_leaves_shallow_states_unchanged(self):
        rng = np.random.default_rng(602)
        traj = np.zeros((56, 1, 531))
        traj[10:40, 0] = rng.normal(size=(30, 531)) * 0.02
        metrics = np.zeros((55, 1, 4))
        metrics[9:39, 0, 2] = 210.0
        original = features(
            traj[:10, 0], traj[10:40, 0], 220, torch.eye(354, 2), 4, 5.0
        )
        original.low = 200
        new = focus_layer({"states": traj, "metrics": metrics}, 220, original)
        self.assertEqual(new.low, 200)
        self.assertFalse(new.features(torch.from_numpy(traj[:10, 0]).float()).any())
        self.assertTrue(new.features(torch.from_numpy(traj[10:40, 0]).float()).any())

    def test_warning_only_charges_motion_toward_a_stop(self):
        q = np.radians([29.0, 29.0, -29.0, -29.0, 0.0])
        v = np.radians([40.0, -40.0, 40.0, -40.0, 0.0])
        before = q.copy(), v.copy()
        risk = stop_risk(q, v, -np.pi / 6, np.pi / 6)
        np.testing.assert_allclose(risk, [1.0, -3.0, -3.0, 1.0, -30.0])
        np.testing.assert_array_equal(q, before[0])
        np.testing.assert_array_equal(v, before[1])

    def test_balance_reserve_only_changes_large_training_offsets(self):
        xy = np.array([[0.0, 0.0], [-15.0, 3.0], [30.0, -6.0]])
        ref = reserve(xy)
        np.testing.assert_allclose(ref, [[0, 0], [-10, 2], [20, -4]])
        np.testing.assert_array_equal(reserve(xy[:2]), xy[:2])
        self.assertEqual(xy[2, 0], 30)

    @unittest.skipUnless(WEIGHT.is_file(), "private policy recordings not installed")
    def test_cannot_loop_a_single_good_recording_to_claim_three_reps(self):
        folder = WEIGHT.parent / "grid"
        if not (folder / "160.npz").exists():
            self.skipTest("recordings not installed")
        run = read_first(folder / "120.npz", 120, 3)
        self.assertEqual(len(run["metrics"]), 3 * PERIOD)
        self.assertEqual(len(run["states"]), 3 * PERIOD + 1)
        with self.assertRaises(ValueError):
            read_first(folder / "160.npz", 160, 2)
        with self.assertRaises(ValueError):
            read_first(folder / "120.npz", 120, 4)

    @torch.no_grad()
    def test_deviation_neurons_are_silent_on_original_motion(self):
        rng = np.random.default_rng(72)
        stable = rng.normal(size=(150, 531)) * 0.001
        deviations = stable[:58].copy()
        deviations[:, 2] += np.linspace(0, 0.08, len(deviations))
        layer = features(stable, deviations, 160, torch.eye(354, 2), 3, 5.0)
        layer.w.fill_(0.1)
        c = torch.as_tensor(code(160))
        self.assertFalse(layer(torch.from_numpy(stable).float(), c).any())
        test = torch.from_numpy(deviations).float()
        self.assertTrue(layer(test, c).any())
        self.assertFalse(layer(test, torch.tensor(0.0)).any())
        torch.testing.assert_close(layer(test, c).flip(0), layer(test.flip(0), c))

    @unittest.skipUnless(WEIGHT.is_file(), "private squat policy not installed")
    @torch.no_grad()
    def test_physics_continuation_is_identical_to_uninterrupted_trajectory(self):
        torch.set_num_threads(1)
        net = SkillPolicy.load(WEIGHT)
        m = model()
        with np.load(ROOT / "verified/web.npz") as data:
            x = stand_state(m, data)
        trial = collect(m, x, net, 140, 2)
        prefix = collect(m, x, net, 140, 1)
        fork = prefix["end"]
        before = fork.data.time
        for n in (63, PERIOD):
            part = collect(m, x, net, 140, branch=fork, steps=n)
            for key in ("states", "metrics", "joints", "contact", "loads", "action"):
                np.testing.assert_array_equal(
                    part[key], trial[key][PERIOD : PERIOD + len(part[key])]
                )
            self.assertEqual(before, fork.data.time)
        whole = evaluate(m, x, lambda obs: net.act(obs, code(140)), 2)
        # The scalar verifier also appends ncon, lumbar and knee angles.
        np.testing.assert_allclose(
            trial["metrics"][:, 0], whole["metrics"][:, :4], atol=1e-10, rtol=0
        )
        for key in ("states", "joints", "loads"):
            np.testing.assert_allclose(trial[key][:, 0], whole[key], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(trial["action"][:, 0], whole["u"])
        with self.assertRaises(ValueError):
            rollout(m, x, None, np.zeros((63, 1, m.nu)), 1)


if __name__ == "__main__":
    unittest.main()
