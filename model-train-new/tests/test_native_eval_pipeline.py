"""Exercise the resident CPU service boundary without reserving a GPU."""

import csv
import io
import json
import unittest
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
from unittest.mock import patch

from motionlab.evaluation.native_eval import plan_groups, scheduling_costs
from motionlab.experiments import pipeline
from motionlab.experiments.pipeline import pb


class ScheduleTests(unittest.TestCase):
    def test_costs_exclude_labels_and_cover_each_case_once(self):
        with TemporaryDirectory() as td:
            path = Path(td) / "history.csv"
            path.write_text(
                "case,attempt_ticks,success\na,11,not-a-label\nb,2,ignored\n"
            )
            self.assertEqual(scheduling_costs(path, ["a", "b"], 461), {"a": 11, "b": 2})
            for bad in ("a,22", "x,22", "a,462", "a,0"):
                path.write_text("case,attempt_ticks\na,11\n" + bad + "\n")
                with self.assertRaises(ValueError):
                    scheduling_costs(path, ["a", "b"], 461)
        jobs = [NS(label=str(n)) for n in range(67)]
        lengths = {job.label: 100 - int(job.label) for job in jobs}
        for size in (1, 3, 4, 7, 8, 12):
            batches = plan_groups(jobs, size, 4, lengths, True)
            self.assertEqual([c for b in batches for c in b], jobs)
            self.assertTrue(all(0 < len(b) <= size for b in batches))

    def test_latency_and_throughput_are_distinct(self):
        groups = [
            dict(started_s=s, trained_s=s + 90, last_file_s=s + 114, cpu_s=70)
            for s in [41, 131, 221]
        ]
        numbers = pipeline.timing(groups, 41)
        self.assertEqual(numbers["first_s"], 114)
        self.assertEqual(numbers["mean_interval_s"], 90)
        self.assertEqual(numbers["amortized_s"], 98)
        self.assertEqual(groups[-1]["tail_s"], 24)
        groups[1]["last_file_s"] = 300
        self.assertEqual(pipeline.timing(groups, 41)["gaps_s"], [145, 35])


WORKER = """
import csv,json,sys
print(json.dumps(dict(event='ready',cases=1,seconds=.1)),flush=True)
for i,line in enumerate(sys.stdin):
    req=json.loads(line)
    assert req['reset']==(i%3==0)
    assert req['balance'] and req['native_group'] and req['pack_rows']
    assert ('history' in req)==(i==0)
    success=(i//3)%2
    row=dict(case='x',policy=req['name'],noise_seed=0,sigma=0,feedback=1,
        period_ticks=461,attempt_ticks=461,uninterrupted_ticks=461,success=success,
        first_failure='',seconds=.002,delta=0)
    with open(req['output'],'x') as f:
        w=csv.DictWriter(f,fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(json.dumps(dict(event='done',name=req['name'],output=req['output'],
        cases=1,hits=success,ticks=461,seconds=.002)),flush=True)
assert i==11
"""


class SeriesTest(unittest.TestCase):
    def test_one_process_qualification_and_three_groups(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            worker = root / "worker.py"
            worker.write_text(WORKER)
            args = pipeline.parser().parse_args(
                [
                    str(root / "out"),
                    "--reference",
                    str(root),
                    "--native",
                    str(worker),
                    "--native-group",
                    "--pack-rows",
                    "--balance",
                    "--history",
                    "times.csv",
                    "--qualify",
                    str(root / "reference.csv"),
                ]
            )
            for name in ("step4.pt", "step8.pt", "policy.pt", "config.json"):
                (root / name).write_text("fixture")
            curve = "".join(
                json.dumps(dict(update=i + 1, episodes=512, condition_ids=[i])) + "\n"
                for i in range(16)
            )
            (root / "curve.jsonl").write_text(curve)
            pb.write_csv(
                args.qualify,
                [
                    dict(
                        case="x",
                        policy=f"full-{i}",
                        noise_seed=0,
                        sigma=0,
                        feedback=1,
                        period_ticks=461,
                        attempt_ticks=461,
                        uninterrupted_ticks=461,
                        success=0,
                        first_failure="",
                        seconds=0.01,
                        delta=0,
                    )
                    for i in pipeline.STEPS
                ],
            )
            ids = list(range(509))
            cases = list(range(65))
            task = NS(
                student=root / "policy.pt",
                count=512,
                geometry=args.geometry,
                cache=args.cache,
                web=args.web,
                device="cpu",
                threads=1,
                pairs=256,
                compact=False,
                dynamics_only=False,
                fused_mass=False,
                parallel_paths=False,
                sigma=0.0006,
                seed=7,
            )
            shared = (NS(device="cpu"), None, None, [])

            def fit(job, setup, objective, on_checkpoint):
                with setup(
                    cases,
                    job.web,
                    job.cache,
                    job.device,
                    job.threads,
                    job.pairs,
                    trace_limits=False,
                    slots=None,
                    tile_pairs=None,
                    compact=False,
                    dynamics_only=False,
                    fused_mass=False,
                    parallel_paths=False,
                ) as value:
                    self.assertIs(value, shared)
                job.out.mkdir()
                for n in pipeline.STEPS:
                    policy = job.out / (str(n) + ".pt")
                    policy.write_text("fixture")
                    on_checkpoint(n, policy)
                (job.out / "summary.json").write_text(json.dumps(dict(episodes=8192)))
                (job.out / "curve.jsonl").write_text(curve)

            with (
                patch.object(
                    pb, "workload", return_value=(task, dict(cases=ids, objective={}))
                ),
                patch.object(
                    pb, "load_policy", return_value=(object(), dict(conditions=[]))
                ),
                patch.object(pb, "training", return_value=cases),
                patch.object(pb, "geometric_exclusions", return_value=[]),
                patch.object(
                    pb,
                    "labels",
                    side_effect=lambda plan: ids if plan is cases else ["x"],
                ),
                patch.object(pb, "worlds", return_value=nullcontext(shared)) as worlds,
                patch.object(pb, "MusclePolicy", return_value=NS(to=lambda *a: None)),
                patch.object(pb, "Objective", return_value=NS(spec={})),
                patch.object(pb, "run", side_effect=fit) as run,
                patch.object(pipeline.torch.cuda, "synchronize"),
                redirect_stdout(io.StringIO()),
            ):
                report = pipeline.main(args)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(worlds.call_count, 1)
            self.assertEqual(
                [g["receipts"][0]["hits"] for g in report["groups"]], [1, 0, 1]
            )
            self.assertTrue(report["qualification"]["comparison"]["exact"])
            self.assertEqual(len(report["gaps_s"]), 2)
            for i in range(1, 4):
                with (args.out / f"group-{i:02d}" / "evaluation.csv").open() as f:
                    self.assertEqual(len(list(csv.DictReader(f))), 3)
