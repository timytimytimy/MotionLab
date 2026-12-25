import os
import unittest
from pathlib import Path

import numpy as np
import opensim as osim
from body_cpu import fixture
from combined_drive import Combined
from joint_start import Joint
from shoulder_motor import Bank


@unittest.skipUnless(os.getenv("TSM_DIR"), "shoulder donor")
class Tests(unittest.TestCase):
    def test_named_dynamics(self):
        folder = Path(os.environ["TSM_DIR"])
        j = Joint(folder)
        spec = fixture()
        j.add(spec)
        m = spec.compile()
        labels = list(j.forces)
        names = [m.actuator(i).name for i in range(m.nu)]
        for side in "rl":
            ix = np.array([i for i, n in enumerate(labels) if n.endswith("_" + side)])
            bank = Bank(folder, [labels[i][6:-2] for i in ix])
            j.banks.append((ix, bank))
        j.codes = np.linspace(0.05, 0.95, 20)
        u = np.zeros((1, 436))
        u[0, 416:] = np.linspace(1, 0, 20)
        expected = np.empty(20)
        for ix, b in j.banks:
            length = [a.getLength(b.orig) for a, _, _ in b.parts]
            b.forces(length, j.codes[ix])
            control = osim.Vector(len(ix), 0.0)
            for i, k in enumerate(ix):
                control.set(i, float(u[0, k + 416]))
            b.model.realizeVelocity(b.state)
            b.model.setControls(b.state, control)
            b.model.realizeDynamics(b.state)
            for i, (_, a, _) in zip(ix, b.parts):
                self.assertEqual(a.getExcitation(b.state), u[0, i + 416])
                expected[i] = a.getActivation(
                    b.state
                ) + 0.001 * a.getActivationDerivative(b.state)
        a = np.zeros(416)
        control = Combined(j, (names + labels)[::-1], u[:, ::-1], 0.001)
        control.bind(m, range(416), names, a, 0.001, 1)
        np.testing.assert_array_equal(control.advance(0, a), a)
        np.testing.assert_allclose(
            control.history[-1][416:], expected, rtol=0, atol=1e-14
        )
        with self.assertRaises(ValueError):
            Combined(j, names, u, 0.001)
        with self.assertRaises(ValueError):
            Combined(j, names + labels, u[:, :416], 0.001)
