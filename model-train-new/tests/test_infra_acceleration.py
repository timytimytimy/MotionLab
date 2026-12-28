"""Topology, mixed-body remap and CPU readout scheduling without a GPU."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from motionlab.evaluation.native_eval_batches import _panel_width
from motionlab.infra.acceleration import Acceleration, _Remap
from motionlab.infra.tree import schedule


class AccelerationTests(unittest.TestCase):
    def test_order_preserving_gather_uses_source_tables_and_old_state(self):
        # Nonmonotonic order, repeated logical bodies and duplicated live padding.
        old = torch.arange(40).reshape(5, 2, 4)
        rows = torch.tensor([3, 1, 4, 3, 1])
        ids = torch.tensor([13, 2, 6, 13, 2])
        state = [old.clone(), old.float()[:, 1].clone(), old[:, 0, 0].clone()]
        expected = [x[rows] for x in state]
        fields = []
        for count in [1, 3, 3, 5]:
            source = torch.arange(count * 8).reshape(count, 2, 4).float()
            fields.append((source, torch.empty((len(ids), 2, 4))))
        _Remap.copy(fields, state, rows, ids)
        for actual, desired in zip(state, expected, strict=True):
            self.assertTrue(torch.equal(actual, desired))
        for src, dest in fields:
            self.assertTrue(torch.equal(src[ids % len(src)], dest))

    def test_reduction_schedule_for_multiple_roots_and_mixed_depth(self):
        for parent in ([0, 0], [0, 0, 1, 0, 2, 1, 5, 5, 3, 0]):
            ends, jobs, children = schedule(parent)
            self.assertEqual(sorted(children), list(range(1, len(parent))))
            for width in [3, 6, 10]:
                expected = np.arange(width * len(parent)).reshape(-1, width)
                actual = expected.copy()
                for i in reversed(range(1, len(parent))):
                    if width != 10 or parent[i]:
                        expected[parent[i]] += expected[i]
                for k in reversed(range(int(width == 10), len(ends) - 1)):
                    dests = set()
                    reads = set()
                    for dest, start, end, _ in jobs[ends[k] : ends[k + 1]]:
                        self.assertNotIn(dest, dests)
                        dests.add(dest)
                        for src in children[start:end]:
                            reads.add(src)
                            actual[dest] += actual[src]
                    self.assertFalse(reads & dests)
                np.testing.assert_array_equal(actual, expected)

    def test_reject_invalid_tree_or_backend(self):
        for parent in ([], [0], [0, 1], [0, 0, -1], [0, 2, 0]):
            with self.assertRaises(ValueError):
                schedule(parent)
        with self.assertRaisesRegex(ValueError, "CUDA"):
            Acceleration(graph_pack=True).install(SimpleNamespace(warp=None))

    def test_cache_tiles_only_partition_output_columns(self):
        for rows, expected in [(12931, 32), (1152, 256), (1, 2048)]:
            columns = _panel_width(rows, 4)
            self.assertEqual(columns, expected)
            self.assertLessEqual(rows * columns * 4, 2 << 20)
        with self.assertRaises(ValueError):
            _panel_width(0, 4)
