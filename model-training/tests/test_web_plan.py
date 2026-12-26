import unittest
from types import SimpleNamespace

import numpy as np
import torch
from web_learn import Interpolant
from web_plan import forecast, solve


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.teacher = SimpleNamespace(pi=SimpleNamespace(obs_norm=torch.nn.Identity()))

    def forward(self, rows):
        return (SimpleNamespace(mean=rows[:, :438]),)


class WebPlan(unittest.TestCase):
    def test_same_state_different_requested_drop(self):
        from web_widths import DepthShepard

        x = torch.zeros(2, 2686, dtype=torch.float64)
        y = torch.stack([torch.zeros(438), torch.ones(438)]).double()
        m = DepthShepard(Encoder(), x, [270, 420])
        self.assertEqual(m.fit(x, y), 0)
        for i, g in enumerate([270, 420]):
            p = DepthShepard(Encoder(), m.centers, g, embedded=True)
            p.load_state_dict(m.state_dict())
            torch.testing.assert_close(p(x[:1])[0].mean[0], y[i], rtol=0, atol=0)

    def test_three_dimensional_leg_closure(self):
        from web_technique import closure

        origin = np.zeros(3)
        h = np.array([0.0, 0.0, 0.4])
        np.testing.assert_allclose(closure(h, origin, -h), [180, 800])
        np.testing.assert_allclose(
            closure(h, origin, np.array([0.3, 0.0, 0.0])), [90, 500]
        )
        with self.assertRaises(ValueError):
            closure(h, origin, origin)

    def test_bounded_optimum(self):
        u = solve(np.eye(3), np.array([-3.0, 0.7, 3.0]), np.array([0.5, 0.5, 0.5]), 1.0)
        np.testing.assert_allclose(u, [0, 0.6, 1], atol=1e-6)

    def test_predictor_carries_fibers_and_activation(self):
        class Case:
            def step(self, L, prev, x, h):
                return prev + L, prev + x, 0.0

        state = np.array([2.0])
        act = np.array([0.5])
        result = forecast(
            Case(),
            np.array([0.5]),
            np.array([1.0]),
            state,
            act,
            np.array([1.0]),
            np.array([[0.01, 0.04, 0]]),
            2,
        )
        np.testing.assert_allclose(result, [0.5 * (2.5 + 2.5 + 0.52)])
        np.testing.assert_array_equal(state, [2.0])
        np.testing.assert_array_equal(act, [0.5])

    def test_interpolation_without_reference_or_phase(self):
        g = torch.Generator().manual_seed(7)
        rows = torch.randn(10, 5842, generator=g)
        targets = torch.rand(10, 438, dtype=torch.float64, generator=g)
        p = Interpolant(Encoder(), rows)
        self.assertLess(p.fit(rows, targets), 1e-12)
        swapped = rows.flip(0)
        swapped[:, 2141:] = 999
        torch.testing.assert_close(
            p(swapped)[0].mean, targets.flip(0), rtol=0, atol=1e-10
        )
        restored = Interpolant(Encoder(), p.centers, embedded=True)
        restored.load_state_dict(p.state_dict())
        torch.testing.assert_close(
            restored(rows)[0].mean, p(rows)[0].mean, atol=0, rtol=0
        )

    def test_widths_reject_duplicate_start_and_incomplete_rep(self):
        import tempfile
        from pathlib import Path

        from web_widths import corpus

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for lock in (49, 50):
                np.savez(
                    d / "verified.npz",
                    stance="400-15",
                    goal_mm=240,
                    reason="recovered",
                    lock=lock,
                    contact="mesh-normal-v2",
                    x=np.zeros((2, 5842)),
                    u=np.zeros((2, 438)),
                    names=np.arange(438),
                )
                if lock == 49:
                    with self.assertRaisesRegex(ValueError, "unverified"):
                        corpus([d])
                else:
                    with self.assertRaisesRegex(ValueError, "conflicting"):
                        corpus([d, d])

    def test_embedding_interpolation_has_no_clock_or_width_input(self):
        from web_widths import Shepard

        gen = torch.Generator().manual_seed(11)
        x = torch.randn(7, 5842, generator=gen)
        y = torch.rand(7, 438, generator=gen, dtype=torch.float64)
        model = Shepard(Encoder(), x)
        self.assertEqual(model.fit(x, y), 0.0)
        shuffled = x.flip(0)
        shuffled[:, 2141:] = 0
        torch.testing.assert_close(model(shuffled)[0].mean, y.flip(0), atol=0, rtol=0)
        w = model.features((x[0:1] + x[1:2]) / 2)
        self.assertTrue(torch.all(w > 0))
        self.assertAlmostEqual(float(w.sum()), 1.0)

    def test_hip_planes_preserve_sign_and_laterality(self):
        from web_technique import hip_planes

        names = [
            "hip_adduction_r",
            "hip_adduction_l",
            "hip_rotation_r",
            "hip_rotation_l",
        ]
        model = SimpleNamespace(
            joint=lambda name: SimpleNamespace(qposadr=[names.index(name)])
        )
        q = np.deg2rad([[-10, -20, -30, -15], [-35, -32, 12, -4]])
        r = hip_planes(model, q, 1)
        self.assertAlmostEqual(r["hip_abduction_bottom_r_deg"], 35)
        self.assertAlmostEqual(r["hip_external_rotation_start_r_deg"], 30)
        self.assertAlmostEqual(r["hip_external_rotation_bottom_r_deg"], -12)
        self.assertAlmostEqual(r["hip_external_rotation_bottom_l_deg"], 4)

    def test_absolute_angle_margin_checks_both_sides_and_entire_trial(self):
        from web_technique import joint_metrics

        def joint(key):
            i = int(key.endswith("_l"))
            return SimpleNamespace(qposadr=[i], range=np.deg2rad([-40.0, 30.0]))

        q = np.deg2rad([[1.0, 3.0], [25.0, 27.0], [29.0, 20.0]])
        r = joint_metrics(SimpleNamespace(joint=joint), q, 1)
        self.assertAlmostEqual(r["ankle_start_deg"], 2.0)
        self.assertAlmostEqual(r["ankle_bottom_deg"], 26.0)
        self.assertAlmostEqual(r["ankle_min_margin_deg"], 1.0)

    def test_shin_tilt_uses_foot_plane(self):
        from web_technique import shin_tilt

        for angle in (0.0, 0.5, 1.2):
            foot = np.array([np.cos(angle), np.sin(angle), 0.0])
            shin = foot * np.tan(np.radians(30)) + [0.0, 0.0, 1.0]
            self.assertAlmostEqual(shin_tilt(shin, foot), 30.0)

    def test_reserve_selection_counts_both_legs_and_hip(self):
        from web_widths import reserve_score

        rows = {
            f"{j}_{s}": {"upper_deg": 30, "peak_deg": 28, "stop_rows": 0}
            for s in "rl"
            for j in ("ankle_angle", "knee_angle", "hip_flexion")
        }
        report = {"substeps": 200, "joints": rows}
        best = reserve_score(report)
        rows["hip_flexion_r"]["peak_deg"] = 29.5
        self.assertLess(best, reserve_score(report))
        rows["ankle_angle_l"]["stop_rows"] = 5
        self.assertEqual(reserve_score(report), (5, -0.5))
