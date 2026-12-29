"""The body chart is optional. Set MOTIONLAB_FLEX_ARCHIVE for the native audit."""

import os
from pathlib import Path
import unittest

import torch
import numpy as np
from motionlab.body.physics import model
from motionlab.models import ResponsiveMotor
from motionlab.training.conditioning import recurrent_update
from .anatomy import ONSET, REFERENCE, LEVER, assemble, fit, source, spring
from .audit import compare
from .technique import Choice


class TransferTest(unittest.TestCase):
    def test_no_tension_and_passive_compression(self):
        mass = 75.0
        x = (
            2
            * LEVER
            * (np.cos(np.deg2rad(ONSET / 2)) - np.cos(np.deg2rad(REFERENCE / 2)))
        )
        a, b, c = spring(mass)
        compression = np.linspace(0.0, x)
        force = a * compression - b * compression**2 + c * compression**3
        self.assertEqual(force[0], 0.0)
        self.assertTrue(np.all(np.diff(force) > 0))
        self.assertAlmostEqual(force[-1], mass)
        self.assertLess(
            float(np.max(np.abs(force / mass - (compression / x) ** 1.5))), 0.025
        )

    def test_native_coupling_range_includes_stationary_point(self):
        q = np.linspace(0.0, 1.0, 20)
        co, limits = fit(q, (q - 0.509) ** 2)
        self.assertAlmostEqual(limits[0], 0.0)
        self.assertAlmostEqual(limits[1], 0.509**2)
        np.testing.assert_allclose(
            np.polynomial.polynomial.polyval(q, co), (q - 0.509) ** 2, atol=1.0e-12
        )

    def test_recurrence_preserves_training_amplitude(self):
        g = torch.Generator().manual_seed(24)

        def rand(*size):
            return torch.randn(*size, generator=g, dtype=torch.float64)

        h = torch.tanh(9.0 * rand(9, 24).sign())
        arr = rand(9, 10)
        net = ResponsiveMotor(
            torch.arange(10),
            rand(10),
            torch.ones_like(arr[0]),
            rand(18, 24),
            rand(24),
            rand(24, 5),
            rand(24, 10),
            rand(24, 14),
            rand(10, 18),
            rand(18),
            rand(24, 24),
        )
        with torch.no_grad():
            recurrent_update(net, h, arr, [rand(9, 3, 10)], logit_scale=9.0)
            y = None
            for i, x in enumerate(arr):
                y = net.hidden(x, y)
                torch.testing.assert_close(y, h[i], atol=1.0e-13, rtol=0)
            with self.assertRaises(ValueError):
                recurrent_update(net, h, arr, [], logit_scale=float("nan"))

    def test_learned_technique_batch_matches_per_person(self):
        c = torch.tensor(
            [
                [0.45, 0.41, 0.40, 0.2],
                [0.452, 0.411, 0.40, 0.199],
                [0.449, 0.41, 0.4, 0.2],
                [0.425, 0.41, 0.40, 0.2],
                [0.427, 0.411, 0.40, 0.199],
                [0.424, 0.41, 0.4, 0.2],
            ],
            dtype=torch.float64,
        )
        group = torch.tensor([0, 0, 0, 1, 1, 1])
        for extended in (False, True):
            gate = Choice.learn(c, group, factorial=extended)
            self.assertTrue(torch.equal(gate.predict(c), group))
            state = gate.state_dict()
            other = Choice(**state)
            torch.testing.assert_close(gate(c), torch.stack([other(x) for x in c]))
            self.assertEqual(float(gate(c[0]).abs().max()), 0.0)
            self.assertTrue(torch.isfinite(gate(c)).all())
        with self.assertRaises(ValueError):
            Choice.learn(torch.ones_like(c), group)

    @unittest.skipUnless(
        os.environ.get("MOTIONLAB_FLEX_ARCHIVE"), "requires private donor"
    )
    def test_chart_and_original_are_isolated(self):
        data = source(Path(os.environ["MOTIONLAB_FLEX_ARCHIVE"]))
        before = model()
        m = assemble(data)
        after = model()
        self.assertEqual(m.nu, 354)
        self.assertEqual(m.opt.timestep, 0.002)
        self.assertEqual(m.ntendon, before.ntendon + 2)
        np.testing.assert_array_equal(before.jnt_range, after.jnt_range)
        np.testing.assert_array_equal(m.actuator_gainprm, before.actuator_gainprm)
        added = [m.geom("KnExtVL_at_fem_" + side + "_wrap").id for side in "rl"]
        self.assertTrue(
            np.all((m.geom_contype[added] | m.geom_conaffinity[added]) == 0)
        )
        for field in ("geom_contype", "geom_conaffinity", "geom_friction"):
            np.testing.assert_array_equal(
                np.delete(getattr(m, field), added, axis=0), getattr(before, field)
            )
        for side in "rl":
            self.assertAlmostEqual(
                np.degrees(m.joint("knee_angle_" + side).range[1]), 140.0
            )
            self.assertAlmostEqual(
                np.degrees(after.joint("knee_angle_" + side).range[1]), 120.0, places=3
            )
        a = compare(m, data)
        for k, threshold in [
            ("tibia_mm", 0.44),
            ("rotation_deg", 0.001),
            ("virtual_work_nm", 1.0e-5),
            ("moment_arm_fd_mm", 1.0e-6),
        ]:
            self.assertLess(max(float(r[k]) for r in a if r[k] != ""), threshold)
