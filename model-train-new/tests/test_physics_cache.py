from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import mujoco as mj
import numpy as np
import torch
from motionlab.infra.episodes import mask_prefix
from motionlab.infra.model_cache import ModelCache, binary


class TestPhysicalCache(unittest.TestCase):
    def test_template_rehydration_and_corrupt_entry(self):
        def model(radius):
            return mj.MjModel.from_xml_string(
                f'<mujoco><worldbody><body><freejoint/><geom type="sphere" size="{radius}"/></body></worldbody></mujoco>'
            )

        with TemporaryDirectory() as tmp:
            cache = ModelCache(Path(tmp).resolve() / "bank", model(0.1), b"test:1")
            cache.budget.reserve = 1
            m = cache.get(b"2", lambda: model(0.2))
            other = cache.get(b"2", lambda: self.fail("recompiled"))
            np.testing.assert_array_equal(binary(m), binary(other))
            entry = next(cache.budget.root.glob("*.mjd"))
            data = entry.read_bytes()
            entry.write_bytes(data[:-3])
            with self.assertRaises(ValueError):
                cache.get(b"2", lambda: model(0.2))

    def test_prefix_includes_exactly_one_failure_event(self):
        lengths = torch.tensor([0, 1, 3, 4, 5, 7, 8, 9])
        duration, terminal = mask_prefix(lengths, 9, 4)
        torch.testing.assert_close(
            4 * duration.sum(0), (lengths + 1).clamp(max=9).float()
        )
        self.assertEqual(terminal.sum(0).tolist(), [1] * 8)
        self.assertTrue((duration[terminal] > 0).all())
        self.assertEqual(terminal.long().argmax(0).tolist(), [0, 0, 0, 1, 1, 1, 2, 2])
