"""Production checkpoint/CSV handoff with a CPU-only protocol fixture."""

import csv
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from motionlab.evaluation.replay import write_csv
from motionlab.experiments.benchmark import AuditStream, verified_rows


def case(name, **kw):
    row = {
        "policy": "full-4",
        "case": name,
        "noise_seed": 0,
        "sigma": 0,
        "feedback": 1,
        "period_ticks": 461,
        "uninterrupted_ticks": 461,
        "success": 1,
    }
    row.update(kw)
    return row


class PipelineTests(unittest.TestCase):
    def test_complete_panel_required(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "panel.csv"
            for changes in (
                {"case": "b"},
                {"policy": "full-8"},
                {"sigma": 1e-4},
                {"feedback": 0},
                {"period_ticks": 460},
                {"uninterrupted_ticks": 460},
            ):
                with self.subTest(changes=changes):
                    row = case("a")
                    row.update(changes)
                    write_csv(p, [row, case("b")])
                    with self.assertRaises(ValueError):
                        verified_rows(p, "full-4", {"a", "b"})
            write_csv(p, [case("a"), case("b", success=0, uninterrupted_ticks=120)])
            self.assertEqual(len(verified_rows(p, "full-4", {"a", "b"})), 2)

    def test_checkpoint_and_result_order(self):
        program = """
import csv,json,sys
for line in sys.stdin:
    req=json.loads(line)
    row=dict(policy=req["name"],case="a",noise_seed=0,sigma=0,feedback=1,period_ticks=461,uninterrupted_ticks=461,success=1)
    with open(req['output'],'x') as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(json.dumps(dict(event="done",name=req["name"],output=req["output"],cases=1,hits=1)),flush=True)
"""
        with (
            TemporaryDirectory() as td,
            subprocess.Popen(
                [sys.executable, "-u", "-c", program],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            ) as proc,
        ):
            out = Path(td)
            stream = AuditStream(proc, out, [4, 8, 16], {"a"})
            stream.begin()
            with self.assertRaises(ValueError):
                stream.send(4, out / "missing.pt")
            ckpt = out / "fixture.pt"
            ckpt.write_bytes(b"complete")
            with self.assertRaises(ValueError):
                stream.send(8, ckpt)
            for key in (4, 8, 16):
                stream.send(key, ckpt)
            self.assertEqual(stream.finish(), 3)
            with (out / "evaluation.csv").open() as f:
                self.assertEqual(
                    [r["policy"] for r in csv.DictReader(f)],
                    ["full-4", "full-8", "full-16"],
                )
