"""Isolation, spacing and matched interventions in the deep-squat comparison."""

from types import SimpleNamespace as Obj
import unittest

import numpy as np
import torch

from .cohort import groups
from .sensor_origin import recenter
from .transfer_batch import balanced, law, unseen


class TransferComparison(unittest.TestCase):
    def test_subject_and_stance_split(self):
        train, held = balanced(), unseen()
        self.assertEqual((len(train), len(held)), (24, 32))
        self.assertTrue(all(len(ws) == 3 for _, ws in train + held))
        self.assertFalse({s for s, _ in train} & {s for s, _ in held})
        self.assertTrue(
            set(w for _, ws in held for w in ws).isdisjoint(
                {w for _, ws in train for w in ws}
            )
        )
        for i in range(4):
            band = {s for s, _ in groups("extended")[i * 16 : (i + 1) * 16]}
            self.assertEqual(sum(s in band for s, _ in train), 4)

    def test_only_selected_axes_change(self):
        q = torch.eye(5, dtype=torch.float64)[:, :2]
        x = torch.randn(
            12, 7, 5, dtype=q.dtype, generator=torch.Generator().manual_seed(12)
        )
        a, b, s, t = [law(q, m) for m in ("iid", "both", "spatial", "smooth")]
        torch.testing.assert_close(a.draw(x), x)
        torch.testing.assert_close(t.draw(x)[..., 2:], x[..., 2:])
        torch.testing.assert_close(b.draw(x)[..., 2:], s.draw(x)[..., 2:])
        torch.testing.assert_close(b.draw(x)[..., :2], t.draw(x)[..., :2] * s.parallel)
        for opt in (a, b, s, t):
            torch.testing.assert_close(opt.whiten(opt.draw(x)), x)

    def test_reset_transform_does_not_change_state_or_see_future(self):
        class Cpu:
            def __call__(self, x):
                return x.numpy()

        act = Cpu()
        act.code = torch.ones(2, 1, dtype=torch.double)
        act.net = Obj(
            body=Obj(indices=torch.tensor([0, 2]), scale=torch.tensor([2.0, 1.0])),
            expected=torch.zeros(1, 2),
            encoder=torch.zeros(1, 1),
            readout=torch.tensor([[1.0, -1.0], [0.0, 0.0]], dtype=torch.double),
        )
        x = np.array([[10.0, 0.0, 3.0], [19.0, 3.0, -2.0]])
        y = x.copy()
        observe = recenter(torch.tensor([1.0, 1.0]))(act, x)
        out = observe(x)
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(out, [[3.0, 0.0, 0.0], [3.0, 3.0, 0.0]])
        np.testing.assert_array_equal(observe(x + 2.0), out + 2.0)
