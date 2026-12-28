"""Instrumentation belongs to a dedicated diagnostic run; never changes a task."""

import unittest
from types import SimpleNamespace

import torch

from motionlab.infra.profiling import PhysicalProfile, TickEvents


class Events(unittest.TestCase):
    def test_substeps_and_readout_are_separate(self):
        graph = TickEvents(SimpleNamespace(device=torch.device("cpu")))
        with self.assertRaises(RuntimeError):
            graph.read()
        for _ in range(2):
            graph.mark("input")
            for _ in range(5):
                graph.mark("kinematics")
                graph.mark("solver")
            graph.mark("post_kinematics")
            graph.mark("output")
            graph.mark("end")
        record = graph.read()
        self.assertEqual(
            set(record), {"input", "kinematics", "solver", "output", "post_kinematics"}
        )
        self.assertTrue(all(x >= 0 for x in record.values()))
        self.assertAlmostEqual(
            sum(record.values()), 1000 * (graph.points[-1][1] - graph.points[0][1])
        )
        self.assertEqual(len(graph.points), 14)

    def test_live_accounting_includes_unsampled_and_fatal_ticks(self):
        p = PhysicalProfile(7)
        w = SimpleNamespace(
            lanes=10, timing=TickEvents(SimpleNamespace(device=torch.device("cpu")))
        )
        p.start()
        p.before(w, 10)
        self.assertFalse(p.active)
        self.assertFalse(p.groups)
        p.enabled = True
        p.start()
        p.before(w, 10)
        self.assertTrue(p.active)
        p.packing(w, 10)
        p.before(w, 9)
        self.assertFalse(p.active)
        p.packing(w, 8)
        self.assertEqual(p.groups[10], dict(ticks=2, live=19, same_size=1, resize=1))
        p.start()
        p.before(w, 10)
        self.assertFalse(p.active)
        with self.assertRaises(ValueError):
            p.report()

    def test_profiling_rejects_incompatible_graph(self):
        with self.assertRaises(ValueError):
            PhysicalProfile(0)
        p = PhysicalProfile(3)
        with self.assertRaises(ValueError):
            p.install(SimpleNamespace(warp=None))
        env = SimpleNamespace(
            world=SimpleNamespace(dynamics_only=True),
            warp=SimpleNamespace(
                buckets={2: object()}, root=SimpleNamespace(graph=object())
            ),
        )
        with self.assertRaisesRegex(ValueError, "graph capture"):
            p.install(env)
