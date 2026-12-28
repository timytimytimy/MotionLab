"""Independent optimum, geometry, and causal forecast checks."""

import unittest
from pathlib import Path

import numpy as np

from deep_commands import command_forecast
from deep_compare import FRESH, HELD, matched_repetitions, whole_trials
from deep_feedback import features, forecast_fit, sensory_fit
from deep_ppo import episode_audit, repeated_credit
from deep_recovery import setting
from deep_reference import support_shift
from deep_refine import backward, geometry
from deep_search import (
    TaskMultipliers,
    UntilTurn,
    bottom_error,
    leg_offset,
    outcome_gain,
    posture_targets,
    tracking_bias,
)
from physics import mj, model, project, tangent
from squat_replay import failure_tick


class FullSequenceTest(unittest.TestCase):
    def test_depth_conditioned_prediction_uses_shared_initial_body_and_no_phase(self):
        code = np.array([[1.0, 1.0, -1.0], [-1.0, 1.0, 1.0], [1.0, -1.0, 1.0]])
        h = np.tanh(code * 11)
        commands = np.array([-1.0, 1.0])
        signals = np.zeros((2, 3, 3))
        signals[:, 0] = 11 * code[0]
        signals[1, 1:] = 3.0
        weights = command_forecast(h, code, signals, commands)
        for c in [-1.0, -0.5, 0.0, 1.0]:
            r = (1 + c) / 2
            obs = signals[0] * (1 - r) + signals[1] * r
            pred = np.column_stack((h[:-1], c * h[:-1])) @ weights
            np.testing.assert_allclose(
                (obs[1:] + pred) * 0.5, 11 * code[1:], atol=1e-10
            )
        signals[1, 0] += 0.2
        with self.assertRaises(ValueError):
            command_forecast(h, code, signals, commands)

    def test_turn_is_causal_and_only_after_an_achieved_depth(self):
        t = UntilTurn(400.0)
        for i, d in enumerate([0.0, 1.0, 0.0, 398.0, 397.0, 400.0, 401.0, 401.0]):
            t.record(i, d)
            self.assertIsNone(t.completed_at)
        t.record(8, 400.5)
        self.assertEqual(t.completed_at, 8)
        t.record(9, 403.0)
        self.assertEqual(t.completed_at, 8)

    def test_no_selection_of_test_streams_or_partial_squats(self):
        rows = [
            {
                "weights": "policy",
                "requested": "2",
                "pass": "1",
                "completed": "2",
                "full_depth": "1",
                "bilateral": "1|1",
                "noise_seed": str(seed),
                "motor_noise": "0.0015" if seed else "0.0",
            }
            for seed in (0, *HELD, *FRESH)
        ]
        self.assertEqual(sum(matched_repetitions(rows).values()), 21)
        for field, value in (
            ("noise_seed", str(HELD[0])),
            ("completed", "1"),
            ("bilateral", "0|1"),
            ("motor_noise", "0.001"),
            ("weights", "half"),
        ):
            with self.assertRaises(ValueError):
                matched_repetitions([*rows[:-1], {**rows[-1], field: value}])

    def test_comparison_freezes_on_first_invalid_physical_tick(self):
        ok = {"pass": True}
        stop = {
            "pass": False,
            "rep": 2,
            "attempt_ticks": 341,
            "uninterrupted_ticks": 316,
            "first_failure": "foot",
        }
        self.assertIsNone(failure_tick([ok, ok], 461))
        self.assertEqual(failure_tick([ok, stop], 461), (778, "foot"))
        self.assertEqual(
            failure_tick([ok, {**stop, "uninterrupted_ticks": 341}], 461), (802, "foot")
        )

    def test_dual_changes_only_for_accepted_candidate_and_recedes_once(self):
        m = TaskMultipliers(3, "hips")
        m.begin(0)
        m.accept(np.array([[1.0, -1.0], [-2.0, 1.0], [0.0, 3.0]]))
        m.begin(0)
        np.testing.assert_equal(m.values, [[1.0, 0.0], [0.0, 1.0], [0.0, 3.0]])
        m.begin(4)
        m.begin(4)
        np.testing.assert_equal(m.values, [[0.0, 1.0], [0.0, 3.0], [0.0, 3.0]])
        m.accept(m.values - 2.0)
        np.testing.assert_equal(m.values, [[0.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            m.begin(0)
        with self.assertRaises(ValueError):
            TaskMultipliers(3, "none")

    def test_second_ppo_cycle_does_not_credit_padding_or_reset_the_stance(self):
        m = model()
        p = 80
        run = {
            "states": np.tile(m.qpos0, (2 * p + 1, 3, 1)),
            "joints": np.zeros((2 * p, 3, 6)),
            "loads": np.zeros((2 * p, 3, 5, 3)),
            "metrics": np.zeros((2 * p, 3, 4)),
        }
        ids = m.jnt_qposadr[1:]
        run["states"][:, :, ids] = m.jnt_range[1:].mean(axis=-1)
        run["loads"][..., :2] = 300
        for start in (0, p):
            run["metrics"][start + 14, :, 2] = 402
            run["joints"][start + 14, :, 1::3] = 110
        run["metrics"][p + 7, 1, 3] = 31
        run["metrics"][p + 7, 2, 3] = 31
        run["metrics"][p + 10 :, 2, 2] = 100
        run["joints"][p + 10 :, 2, 1::3] = 90
        status, returns = repeated_credit(m, run, 400, p)
        np.testing.assert_array_equal(status["valid"], [160, 87, 87])
        np.testing.assert_array_equal(status["completed"], [2, 1, 1])
        self.assertEqual(returns[1], returns[2])
        self.assertGreater(returns[0], returns[1])
        run["joints"][p:, 0, 1::3] += 7
        status, _ = repeated_credit(m, run, 400, p)
        self.assertEqual(status["completed"][0], 1)

    def test_missing_final_ppo_cycle_fails_even_if_first_passes(self):
        row = {
            "pass": 1,
            "uninterrupted_ticks": 461,
            "hips_below_knees": 1,
            "physical_prefix_peak_mm": 402.5,
        }
        self.assertFalse(episode_audit([row], 2)["pass"])
        score = episode_audit([row, {**row, "hips_below_knees": 0}], 2)
        self.assertTrue(score["pass"])
        self.assertFalse(score["full_depth"])
        self.assertEqual(score["uninterrupted_ticks"], 922)

    def test_persistent_tracking_error_has_physical_units_and_no_standing_pressure(
        self,
    ):
        dz = np.array([0.0, -0.003, 0.004])
        dh = np.array([[0.0, 0.0], [0.007, 0.0], [0.0, 0.006]])

        def score(drop, axes):
            return bottom_error(
                402.5, np.array([-6.0, -6.0]), 404.0, drop, dz, dh, axes
            )

        both = score(402.5, "both")
        np.testing.assert_allclose(
            np.maximum(both, 0), [[0] * 4, [1.5, 0, 2.0, 0], [0, 2.5, 0, 1.0]]
        )
        np.testing.assert_allclose(score(0, "both"), 0)
        np.testing.assert_allclose(score(201.25, "depth"), both[:, :2] / 2)
        np.testing.assert_allclose(score(201.25, "hips"), both[:, 2:] / 2)

    def test_recovery_study_requires_every_rep_below_parallel(self):
        valid = {"pass": 1, "hips_below_knees": 1, "goal_mm": 400}
        self.assertEqual(setting([valid, valid]), {"width": 384, "joint_code": True})
        for k in valid:
            with self.assertRaises(ValueError):
                setting([valid, {**valid, k: 0}])

    def test_support_registration_keeps_absolute_com_and_engine_state(self):
        m = model()
        q = np.tile(m.qpos0, (5, 1))
        q[-1, :3] += [0.011, -0.004, 0.002]
        before = q.copy()
        shift = support_shift(m, q)
        np.testing.assert_allclose(shift, [0.011, -0.004])
        original = q, np.zeros((5, m.nv)), np.ones((5, 3)), np.zeros((5, 3))
        shape = q.copy(), np.ones((5, m.nv)), np.zeros((5, 3)), np.ones((5, 3))
        shape[0][-1, 2] += 0.005
        points, rates, position, speed = posture_targets(original, shape, shift)
        np.testing.assert_allclose(points[:, :2], q[:, :2] + shift)
        np.testing.assert_array_equal(points[:, 2:], shape[0][:, 2:])
        np.testing.assert_array_equal(rates, shape[1])
        np.testing.assert_array_equal(position, original[2])
        np.testing.assert_array_equal(speed, original[3])
        np.testing.assert_array_equal(q, before)
        with self.assertRaises(ValueError):
            posture_targets(original, shape, [0.0, 0.0, 0.1])
        shape[0][0, 2] += 0.001
        with self.assertRaises(ValueError):
            posture_targets(original, shape, shift)

    def test_recorded_squats_count_once_and_check_both_hips(self):
        r = {
            "network": "k",
            "precision": "float32",
            "motor_noise": "0.001",
            "noise_seed": "10",
            "requested": "2",
            "group": "test",
            "rep": "1",
            "pass": "1",
            "hips_below_knees": "1",
            "uninterrupted_ticks": "461",
            "first_failure": "",
        }
        tail = {**r, "rep": "2", "hips_below_knees": "0"}
        (score,) = whole_trials([r, tail])
        self.assertEqual(
            (score["passed"], score["full_depth"], score["valid_ticks"]), (1, 0, 922)
        )
        fail = {
            **r,
            "pass": "0",
            "uninterrupted_ticks": "62",
            "first_failure": "support",
        }
        (score,) = whole_trials([fail])
        self.assertEqual(
            (score["passed"], score["full_depth"], score["valid_ticks"]), (0, 0, 62)
        )
        for batch in ([r], [r, r], [fail, tail]):
            with self.assertRaises(ValueError):
                whole_trials(batch)

    def test_relative_position_cancels_ground_translation_only(self):
        ref = np.random.default_rng(44).normal(size=(10, 3))
        raw = ref[None] + np.array([[0.013, -0.001, 0.004], [-0.015, 0, 0]])[:, None]
        saved = raw.copy()
        a = leg_offset(raw, ref, relative=False)
        b = leg_offset(raw, ref, relative=True)
        np.testing.assert_allclose(b[:, :4, :2], 0.0, atol=1e-14)
        np.testing.assert_array_equal(b[:, 4:], a[:, 4:])
        np.testing.assert_array_equal(b[..., 2], a[..., 2])
        np.testing.assert_array_equal(raw, saved)
        raw[0, 0, 0] += 0.1
        self.assertAlmostEqual(leg_offset(raw, ref, relative=True)[0, 0, 0], 0.1)

    def test_outcome_fit_uses_cross_effects_and_preserves_omitted_axes(self):
        response = np.array([[-2.0, 0.1], [1.0, -3.0]])
        origin = np.array([407.0, 1.0])
        values = origin + np.array([[0, 0], [1, 0], [0, 1], [1, 1]]) @ response
        gain = outcome_gain(values, 400)
        np.testing.assert_allclose(origin + gain @ response, [404.0, -1.0])
        with self.assertRaises(ValueError):
            outcome_gain(np.ones((4, 2)), 400)
        x = np.ones((25, 3))
        a = tracking_bias(x, 4, "both", gain)
        b = tracking_bias(x, 4, "depth", gain)
        c = tracking_bias(x, 4, "hips", gain)
        np.testing.assert_allclose(a[0], b[0] + c[0])
        np.testing.assert_array_equal(b[0][:, 1:], 0.0)
        np.testing.assert_array_equal(c[0][:, 0], 0.0)

    def test_robust_fit_preserves_start_and_limits_measured_amplification(self):
        rng = np.random.default_rng(23)
        signals = rng.standard_normal((17, 14))
        desired = rng.choice([-11.0, 11.0], size=(17, 10))
        D = rng.normal(size=(36, 14))
        D[:, 0] = 0
        signals[:, 0] = 1
        W = sensory_fit(signals, desired, D.T @ D, 36)
        U = sensory_fit(signals, desired, D.T @ D, 36, robust=True)
        np.testing.assert_allclose(signals[0] @ U, desired[0])
        self.assertLess(np.linalg.norm(D @ U), np.linalg.norm(D @ W))

    def test_affine_step_matches_stacked_least_squares(self):
        # Compare against a dense independent solve over all actions at once.
        h, k, n = 5, 2, 6
        rng = np.random.default_rng(27)
        A = rng.normal(size=(h, n, n)) * 0.4
        B = rng.normal(size=(h, k, n))
        J = rng.normal(size=(h, 3, n))
        residual = rng.normal(size=(h, 3))
        gains, shift = backward(A, B, J, residual)
        z = np.zeros(n)
        controls = []
        for i in range(h):
            action = gains[i] @ z + shift[i]
            controls.extend(action)
            z = z @ A[i] + action @ B[i]

        def objective(u):
            z = np.zeros(n)
            score = []
            for i, action in enumerate(u.reshape(h, k)):
                z = z @ A[i] + action @ B[i]
                score.extend(
                    [
                        z[:-k],
                        z[-k:] * np.sqrt(0.02),
                        J[i] @ z + residual[i],
                        action * np.sqrt(30.0),
                    ]
                )
            return np.concatenate(score)

        base = objective(np.zeros(k * h))
        derivative = np.column_stack([objective(u) - base for u in np.eye(k * h)])
        solution = np.linalg.lstsq(derivative, -base, rcond=None)[0]
        np.testing.assert_allclose(controls, solution, atol=1.0e-11)
        _, unchanged = backward(A, B, J, residual * 0.0)
        np.testing.assert_allclose(unchanged, 0)

    def test_ambiguous_current_observation_requires_real_history(self):
        signals = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
        code = np.array([[1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]])
        desired = 11 * code
        W = sensory_fit(signals, desired, np.eye(2), 5)
        current = signals @ W
        np.testing.assert_allclose(current[0], desired[0])
        np.testing.assert_allclose(current[1], current[2])
        forecast = forecast_fit(np.tanh(desired), code, measured=current)
        h = np.tanh(current[0])
        for i in [1, 2]:
            h = np.tanh((current[i] + h @ forecast) / 2)
            np.testing.assert_allclose(h, np.tanh(desired[i]))
        with self.assertRaises(ValueError):
            forecast_fit(np.tanh(desired), code, measured=current + 2)

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "runs/deep/precise/serial.npz").exists(),
        "No local physical recording",
    )
    def test_joint_and_com_derivatives_with_free_root(self):
        m = model()
        d = mj.MjData(m)
        with np.load(
            Path(__file__).resolve().parents[1] / "runs/deep/precise/serial.npz"
        ) as r:
            d.qpos[:] = r["states"][200, : m.nq]
        project(m, d)
        p = d.qpos.copy()
        _, jac = geometry(m, d, True)
        _, jac2, stabilizer = geometry(m, d, True, balance=True)
        np.testing.assert_allclose(jac2, jac)
        np.testing.assert_allclose(stabilizer[:2, :2], 0.02 * np.eye(2))
        np.testing.assert_allclose(stabilizer[2:, :2], 0.02 * np.eye(2))
        _, idx = tangent(m)
        scale = features(m)[1][: len(idx)]
        rng = np.random.default_rng(8)
        for dx in rng.standard_normal((5, len(idx))):

            def value(e, dx=dx):
                d.qpos[:] = p
                d.qpos[idx] += scale * e * dx
                d.qpos[3:7] /= np.linalg.norm(d.qpos[3:7])
                project(m, d)
                return geometry(m, d, False)

            finite = (value(1.0e-5) - value(-1.0e-5)) / 2.0e-5
            np.testing.assert_allclose(jac @ dx, finite, atol=1.0e-7)
        np.testing.assert_allclose(jac[:, 2], [0.02, 0, 0], atol=1e-10)


if __name__ == "__main__":
    unittest.main()
