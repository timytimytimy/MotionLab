import json
import os
import unittest
from pathlib import Path

from body_checkpoint import checksum
from checkpoint_probe import trial
from squat_transition import Episode, Review
from test_squat_transition import LOW, TOP, step, stream


class FakeSession:
    squat = True
    args = (None, None, 1, 100)

    def close(self):
        pass

    def checkpoint(self):
        return {"data": {"step": 40}}

    def reset(self, snapshot=None):
        return 42


class TestCheckpoint(unittest.TestCase):
    def test_events(self):
        s = stream()
        e = Episode(
            FakeSession(),
            s.judge.spec,
            s.rules,
            lambda o, i: Review("synthetic", 1, TOP),
        )
        e.reset()
        step(e.stream, TOP)
        for _ in range(3):
            step(e.stream, LOW)
        saved = json.loads(json.dumps(e.checkpoint()))
        expected = [step(e.stream, TOP) for _ in range(50)]
        self.assertEqual(expected[-1].status, "success")
        self.assertEqual(e.reset(snapshot=saved), 42)
        self.assertEqual([step(e.stream, TOP) for _ in range(50)], expected)
        saved["data"]["phi"] = 99
        with self.assertRaises(ValueError):
            e.reset(snapshot=saved)
        saved["data"]["tick"] = 5
        saved["checksum"] = checksum(saved["data"])
        with self.assertRaises(ValueError):
            e.reset(snapshot=saved)

    @unittest.skipUnless(os.getenv("TSM_DIR") and os.getenv("DN_PROBE"), "body assets")
    def test_resume(self):
        rows = list(
            trial(Path(os.environ["TSM_DIR"]), os.environ["DN_PROBE"], 1, "left_half")
        )
        self.assertEqual(len(rows), 4)
        self.assertEqual(max(r["qvel"] for r in rows), 0)
