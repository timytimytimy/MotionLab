"""Regression tests for repeated control, corrective data and PPO at 400 mm."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from motionlab.body.anatomy import stand_state
from motionlab.body.physics import model
from motionlab.data.corrections import neighborhood, project
from motionlab.data.feedback import (
    ResponsiveMotor,
    augment,
    forecast_fit,
    noise_filter,
    schedule,
)
from motionlab.data.search import (
    measured_error,
    relative_height,
    tracking_bias,
    upper_shape,
)
from motionlab.evaluation.replay import cycles
from motionlab.experiments.settings import ROOT as PROJECT_ROOT
from motionlab.experiments.studies._shared.comparisons import complete
from motionlab.experiments.studies._shared.trials import log_prob, update
from motionlab.experiments.studies.deep_squat.deep_compare import paired
from motionlab.experiments.studies.deep_squat.deep_ppo import (
    CorrectionPolicy,
    verify_initial,
)
from motionlab.experiments.studies.deep_squat.deep_summary import posture, training_data
from motionlab.training.conditioning import align

RUNS = PROJECT_ROOT / "runs"
WEB = RUNS / "verified/web.npz"
BODY = RUNS / "deep/visits2/both/encoded/policy.pt"
DATA = RUNS / "deep/precise/interior"
REPEATED = RUNS / "deep/second/round1/encoded/float32.npz"


class VisitTest(unittest.TestCase):
    def test_calibration_corrects_only_the_selected_loss_coordinates(self):
        x = np.tile([-0.004, 0.007, 0.003], (21, 1))
        x[9, 0] -= 0.003
        origin = x.copy()
        all_pos, all_speed = tracking_bias(x, 4, "both")
        z, z_speed = tracking_bias(x, 4, "depth")
        legs, leg_speed = tracking_bias(x, 4, "hips")
        np.testing.assert_array_equal(x, origin)
        np.testing.assert_allclose(all_pos, z + legs)
        np.testing.assert_array_equal(all_speed, z_speed)
        np.testing.assert_array_equal(z[:, 1:], 0)
        np.testing.assert_array_equal(legs[:, 0], 0)
        np.testing.assert_array_equal(leg_speed, 0)
        self.assertTrue(-0.007 < z[9, 0] < -0.004)
        np.testing.assert_array_equal(tracking_bias(x, 4, "none")[0], 0)
        with self.assertRaises(ValueError):
            tracking_bias(x, 4, "other")
        x[11, 0] = np.nan
        with self.assertRaises(ValueError):
            tracking_bias(x, 4, "both")

    def test_paired_noise_streams_cannot_be_reused_or_replaced(self):
        expected = {(0, 0), (1, 0), (0, 7), (1, 7)}
        rows = [
            {"batch": batch, "noise_seed": noise, "predictive": p, "ppo_seed": seed}
            for batch, noise in (("first", 13), ("first", 15), ("next", 19))
            for p, seed in expected
        ]
        self.assertEqual(paired(rows, expected)["first"][0, 0], {13, 15})
        for bad in (
            rows[:-1],
            rows + [rows[-1]],
            rows[:-1] + [{**rows[-1], "noise_seed": 21}],
            [{**r, "noise_seed": 15} if r["batch"] == "next" else r for r in rows],
        ):
            with self.assertRaises(ValueError):
                paired(bad, expected)

    def test_upper_body_geometry_uses_offsets_without_pelvis_translation(self):
        points = np.random.default_rng(7).normal(size=(4, 10, 3))
        offsets = upper_shape(points)
        np.testing.assert_allclose(offsets[:, 0], points[:, 6] - points[:, 0])
        np.testing.assert_allclose(offsets[:, 3], points[:, 9] - points[:, 7])
        np.testing.assert_allclose(
            upper_shape(points + [2, -4, 1]), offsets, atol=1e-14
        )
        with self.assertRaises(ValueError):
            upper_shape(points[:, :6])

    def test_height_uses_each_side_and_ignores_global_translation(self):
        pts = np.zeros((2, 6, 3))
        pts[:, :, 2] = [0.35, 0.40, 0.36, 0.37, 0.09, 0.1]
        pts[1] += np.array([0.04, -0.1, 0.015])
        expected = np.array([[-0.01, 0.03], [-0.01, 0.03]])
        np.testing.assert_allclose(relative_height(pts), expected)
        with self.assertRaises(ValueError):
            relative_height(pts[:, :4])

    def test_causal_training_excludes_wraparound(self):
        codes = np.eye(5)
        labels = np.roll(codes, -1, axis=1)
        transition = forecast_fit(codes, labels)
        np.testing.assert_allclose(codes[:-1] @ transition, 11 * labels[1:])
        np.testing.assert_array_equal(codes[-1] @ transition, np.zeros(5))
        with self.assertRaises(ValueError):
            forecast_fit(codes[:1], labels[:1])

    def test_filter_is_fitted_only_to_measured_perturbations(self):
        raw = np.zeros((5, 6, 3))
        idx = [0, 2]
        np.testing.assert_allclose(noise_filter(raw, idx, np.ones(2)), np.eye(2))
        raw[:, :, 0] = 2
        filt = noise_filter(raw, idx, np.ones(2))
        self.assertLess(filt[0, 0], filt[1, 1])
        self.assertAlmostEqual(filt[1, 1], 1)

    def test_count_episodes_not_just_finished_repetitions(self):
        row = {
            "network": "V",
            "precision": "float32",
            "motor_noise": "0.001",
            "noise_seed": "301",
            "group": "abc",
            "rep": "1",
            "requested": "2",
            "pass": "1",
        }
        self.assertFalse(complete([row])[0]["passed"])
        self.assertTrue(complete([row, dict(row, rep="2")])[0]["passed"])
        with self.assertRaises(ValueError):
            complete([row, row])

    @unittest.skipUnless(
        (RUNS / "deep/rl/test-7.csv").exists(), "no PPO evaluation installed"
    )
    def test_baseline_never_contributes_to_a_ppo_group(self):
        updates, trials = training_data(RUNS / "deep/rl", [7])
        self.assertEqual(len(updates), 64)
        self.assertEqual(len(trials), 95)
        for group in (
            "base",
            "7-episode-scalar",
            "7-episode-vector",
            "7-window-scalar",
            "7-window-vector",
        ):
            selected = [r for r in trials if r["group"] == group]
            self.assertEqual(len(selected), 19)
            self.assertTrue(
                all(bool(int(r["baseline"])) == (group == "base") for r in selected)
            )
        with self.assertRaises(ValueError):
            training_data(RUNS / "deep/rl", [7, 7])

    def test_full_decision_schedule_even_when_period_is_not_divisible(self):
        start, dt = schedule(461, 4, 2)
        self.assertEqual(len(dt), 232)
        self.assertEqual(dt.sum(), 922)
        np.testing.assert_array_equal(start[[0, 115, 116, 231]], [0, 460, 461, 921])
        np.testing.assert_array_equal(dt[[0, 115, 116, 231]], [4, 1, 4, 1])
        self.assertEqual(np.sum(dt == 4), 230)
        for args in [(0, 4, 2), (461, 0, 2), (461, 4, -1)]:
            with self.assertRaises(ValueError):
                schedule(*args)

    def test_neighborhood_and_active_projection_are_in_physical_units(self):
        path = np.array([[0, 0], [3, 4], [3, 6], [3, 10]], dtype=float)
        np.testing.assert_allclose(neighborhood(path), [5, 2, 2, 4])
        delta = np.array([[0.0, 0.25, 0.18, -0.09]])
        axes = np.array([[0.0, 1.0], [-1.0, 0.0]])
        np.testing.assert_allclose(project(delta, [1], 0.5, axes), [[0.5, 0.5, 1.0]])

    def test_visits_do_not_replace_actions_or_copy_bad_labels(self):
        cfg = {"initial": "stance", "actions": "teacher", "block": 4}
        meta = {"initial": "stance", "source": "teacher", "block": 4}
        data = {k: np.ones((2, 1, 1)) for k in ["X", "Y", "raw", "action"]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(meta))
            np.savez(
                path / "branches.npz",
                X=3 * data["X"],
                Y=6 * data["Y"],
                raw=8 * data["raw"],
                action=-data["action"],
            )
            for e in [True, False]:
                for d in [True, False]:
                    r, _ = augment(data, cfg, path, e, d)
                    self.assertIs(r["action"], data["action"])
                    self.assertEqual(r["raw"].shape[1], 1 + int(e))
                    self.assertEqual(r["X"].shape[1], 1 + int(d))
                    if d:
                        np.testing.assert_allclose(r["Y"][:, 1], 2 * r["X"][:, 1])
                        np.testing.assert_allclose(r["X"][:, 1], 1)
            with self.assertRaises(ValueError):
                augment(data, dict(cfg, actions="other"), path, True, True)

    def test_alignment_preserves_full_body_response(self):
        r = np.random.default_rng(817)
        axes = np.linalg.qr(r.normal(size=(8, 12, 4)))[0]
        target = np.linalg.qr(r.normal(size=axes.shape))[0]
        feedback = r.normal(size=(8, 4, 11))
        dz = r.normal(size=(8, 7, 1))
        da = r.normal(size=(8, 12, 1))

        def predict(basis, gain):
            sensor = np.concatenate((dz, basis.swapaxes(-1, -2) @ da), axis=1)
            return basis @ gain @ sensor

        rotation, gain = align(axes, feedback, target)
        np.testing.assert_allclose(
            predict(axes, feedback), predict(rotation, gain), atol=1e-12
        )


def tiny_policy(modes):
    rng = np.random.default_rng(712)
    u, n, w, k = 35, 3, 6, 31
    body = ResponsiveMotor(
        np.arange(n + u),
        np.zeros(n + u),
        np.ones(n + u),
        rng.normal(size=(n + u, w)),
        np.zeros(w),
        rng.normal(size=(w, u)) * 0.01,
        rng.normal(size=(w, u * k)) * 0.01,
        rng.normal(size=(w, k * (k + n))) * 0.01,
    )
    return CorrectionPolicy(body, torch.zeros(w, u), modes, 4, 0.1)


class PolicyTest(unittest.TestCase):
    def test_ppo_and_body_carry_prediction_across_multiple_decisions(self):
        net = tiny_policy(1)
        net.body.forecast = torch.nn.Parameter(torch.eye(6) * 1.5, requires_grad=False)
        x = torch.randn(9, 2, 38, generator=torch.Generator().manual_seed(83))
        plain = net.body.controller()
        policy = net.deterministic()
        sensed = net.sensor_stream()
        for obs in x:
            y = plain(obs)
            torch.testing.assert_close(y, policy(obs), rtol=0, atol=0)
            torch.testing.assert_close(y, sensed(obs)[1], rtol=0, atol=0)
        torch.testing.assert_close(net.body.controller()(x[-1]), net.body(x[-1]))
        self.assertGreater((net.body(x[-1]) - y).abs().max().item(), 1e-7)

    def test_ppo_likelihood_is_for_latent_action(self):
        generator = torch.Generator().manual_seed(42)
        for modes in [1, 31]:
            x = torch.randn(8, modes, generator=generator, dtype=torch.float64)
            mean = torch.randn(8, modes, generator=generator, dtype=torch.float64)
            expected = torch.distributions.Normal(mean, 0.1).log_prob(x).sum(-1)
            torch.testing.assert_close(log_prob(x, mean, 0.1), expected)

    def test_ppo_gradient_changes_actor_and_critic_only(self):
        generator = torch.Generator().manual_seed(77)
        for modes in [1, 31]:
            net = tiny_policy(modes)
            x = torch.randn(40, 38, generator=generator)
            z, current, _, _ = net.encode(x)
            torch.testing.assert_close(net.deterministic()(x), current, rtol=0, atol=0)
            action = 0.1 * torch.randn(40, modes, generator=generator)
            ret = action[:, 0] * 5.0 + 0.05
            old = {k: v.clone() for k, v in net.body.state_dict().items()}
            report = update(
                net, torch.optim.Adam(net.parameters(), lr=0.0001), z, action, ret
            )
            self.assertEqual(report["decisions"], len(x))
            self.assertGreater(report["kl"], 0)
            self.assertTrue(np.isfinite(list(report.values())).all())
            self.assertGreater(net.critic(z).abs().max().item(), 0)
            for k, v in net.body.state_dict().items():
                torch.testing.assert_close(old[k], v, atol=0, rtol=0)


@unittest.skipUnless(
    WEB.exists() and BODY.exists() and (DATA / "impulses.npz").exists(),
    "local 400 mm experiment is not installed",
)
class PhysicalPolicyTest(unittest.TestCase):
    @unittest.skipUnless(REPEATED.exists(), "missing repeated trial")
    def test_calibration_uses_real_positions_and_refuses_another_prefix(self):
        m = model()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            with np.load(REPEATED, allow_pickle=False) as f:
                run = dict(f)
            n = int(run["period"])
            x = run["states"][0]
            u = run["u"][:n].copy()
            ref = (run["states"][n:, : m.nq],)
            np.savez(p / "serial.npz", **run)
            residual, _ = measured_error(m, p, ref, u, x, 400)
            np.testing.assert_allclose(residual, 0)
            u[0, 0] += 0.01
            with self.assertRaises(ValueError):
                measured_error(m, p, ref, u, x, 400)
            run["loads"][n + 5, 1, 0] = 0
            np.savez(p / "serial.npz", **run)
            with self.assertRaises(ValueError):
                measured_error(m, p, ref, run["u"][:n], x, 400)

    def test_warm_start_and_saved_policy_are_identical(self):
        m = model()
        with np.load(WEB, allow_pickle=False) as f:
            x = stand_state(m, f)
        net, cfg = CorrectionPolicy.warm_start(BODY, DATA, 31, 4, 0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            net.save(path, cfg)
            reloaded, meta = CorrectionPolicy.load(path)
            self.assertEqual(meta["actions"], cfg["actions"])
            self.assertAlmostEqual(
                verify_initial(m, x, reloaded, meta), 404.26, places=2
            )

    @unittest.skipUnless(REPEATED.exists(), "missing continuous run")
    def test_later_success_never_erases_an_earlier_failure(self):
        m = model()
        with np.load(REPEATED, allow_pickle=False) as f:
            r = dict(f)
        self.assertEqual([a["pass"] for a in cycles(m, r, 400)], [1, 1])
        rows = posture(m, r, cycles(m, r, 400))
        for row in rows:
            vertical = row["hip_drop_mm"] + sum(
                v for k, v in row.items() if k.startswith("relative_")
            )
            self.assertAlmostEqual(row["com_drop_mm"], vertical, places=6)
        self.assertLess(rows[0]["hip_z_mm"], rows[0]["knee_z_mm"])
        self.assertGreater(rows[1]["hip_z_mm"], rows[1]["knee_z_mm"])
        for item in rows:
            self.assertAlmostEqual(
                item["end_trunk_deg"] - rows[0]["start_trunk_deg"],
                item["end_trunk_change_deg"],
            )
            self.assertGreaterEqual(
                item["tail_trunk_max_change_deg"], abs(item["end_trunk_change_deg"])
            )
            self.assertGreater(item["tail_trunk_range_deg"], 0)
        r["loads"][21, 3, 0] = 0
        self.assertEqual([a["pass"] for a in cycles(m, r, 400)], [0, 0])
        self.assertEqual(cycles(m, r, 400)[0]["uninterrupted_ticks"], 21)
        with self.assertRaises(ValueError):
            posture(m, r, cycles(m, r, 400))
