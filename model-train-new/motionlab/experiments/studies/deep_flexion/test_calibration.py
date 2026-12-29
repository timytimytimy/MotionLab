from types import SimpleNamespace
import unittest
import numpy as np
from .calibration import FIELDS, certify, fingerprint


class CrossArchitecture(unittest.TestCase):
    def test_only_verified_small_rounding(self):
        source = {f: np.array([1.0]) for f in FIELDS}
        source["actuator_trnid"] = np.array([2], dtype=np.int32)
        model = SimpleNamespace(
            opt=SimpleNamespace(
                timestep=0.002, iterations=5, ls_iterations=10, gravity=[0, 0, -9.81]
            ),
            **source,
        )
        expected = fingerprint(model)
        model.eq_data = np.array([1.0 + 3e-15])
        self.assertEqual(list(certify(model, expected, source)), ["eq_data"])
        with self.assertRaises(ValueError):
            certify(model, "invalid", source)
        model.jnt_range = np.array([1.0 + 1e-9])
        with self.assertRaises(ValueError):
            certify(model, expected, source)
        model.jnt_range = source["jnt_range"]
        model.opt.iterations += 1
        with self.assertRaises(ValueError):
            certify(model, expected, source)
        model.opt.iterations -= 1
        model.actuator_trnid = np.array([3], dtype=np.int32)
        with self.assertRaises(ValueError):
            certify(model, expected, source)
