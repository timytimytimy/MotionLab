"""Depth-first retry policy, independent of the optimizer and training jobs."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from motionlab.data.clip_store import SCHEMA, catalogue
from motionlab.data.reference_plan import (
    FULL_DEPTH_TRIES,
    attempt_limit,
    band,
    partition,
    proposal,
)
from motionlab.evaluation.reference_quality import depth_check
from motionlab.experiments import reference_library as library
from motionlab.infra.storage import Budget

PLAN = json.loads((library.ROOT / "configs/squat-library.json").read_text())


class DepthSearch(unittest.TestCase):
    def test_frozen_depth_diverse_retries_and_partition(self):
        for slot in range(0, 30, 3):
            cases = [proposal(PLAN, slot, i) for i in range(FULL_DEPTH_TRIES)]
            first = cases[0]
            if first["subject"] < len(PLAN["reviewed"]):
                self.assertEqual(
                    first["depth"], PLAN["reviewed"][first["subject"]]["depth"]
                )
            for c in cases:
                self.assertFalse(c["fallback"])
                self.assertEqual(c["depth"], first["depth"])
                self.assertEqual(c["shape"], first["shape"])
                self.assertEqual(c["target_grade"], first["target_grade"])
                self.assertEqual(
                    c.get("seek_contact", False), first.get("seek_contact", False)
                )
                self.assertEqual(partition(PLAN, c["width"], c["toe"]), first["split"])
            self.assertEqual({c["arms"] for c in cases}, {"reach", "down", "chest"})
            self.assertGreater(len({band(c["width"], c["toe"]) for c in cases}), 1)
            self.assertEqual(
                len(
                    {
                        (
                            c["width"],
                            c["toe"],
                            c["shin"],
                            c["arms"],
                            tuple(c["clock_cs"]),
                        )
                        for c in cases
                    }
                ),
                FULL_DEPTH_TRIES,
            )
            last = proposal(PLAN, slot, FULL_DEPTH_TRIES)
            self.assertTrue(last["fallback"])
            self.assertLess(last["depth"], first["depth"])
            self.assertEqual(last["target_depth"], first["depth"])
            self.assertEqual(proposal(PLAN, slot, 90)["depth"], last["depth"])
        self.assertEqual(attempt_limit(0, None), 40)
        self.assertEqual(attempt_limit(1, None), 6)
        self.assertEqual(attempt_limit(0, 2), 2)

    def test_readback_one_level_only_and_no_changes_to_fixed_panels(self):
        for slot, requested, fallback in [
            (6, "contact", "below"),
            (0, "below", "parallel"),
        ]:
            primary = proposal(PLAN, slot, 5)
            late = proposal(PLAN, slot, FULL_DEPTH_TRIES)
            for goal in (primary, late):
                self.assertTrue(depth_check(goal, dict(achieved=requested)))
                self.assertFalse(depth_check(goal, dict(achieved="partial")))
            self.assertFalse(depth_check(primary, dict(achieved=fallback)))
            row = dict(achieved=fallback)
            self.assertTrue(depth_check(late, row))
            self.assertFalse(row["target_met"])
        self.assertFalse(
            depth_check(proposal(PLAN, 6, FULL_DEPTH_TRIES), dict(achieved="parallel"))
        )
        row = dict(achieved="below")
        self.assertTrue(depth_check(dict(requested="deep", seek_contact=True), row))
        self.assertNotIn("target_met", row)

    def test_resume_preserves_search_budget_and_reports_missed_target(self):
        p = argparse.ArgumentParser()
        library.arguments(p)
        seen = []

        def simulate(job):
            case, _, _ = job
            seen.append(case["attempt"])
            metrics = dict(achieved="parallel")
            good = depth_check(case, metrics)
            info = dict(
                case=case,
                schema=SCHEMA,
                metrics=metrics,
                worker_s=0.0,
                reasons=[] if good else ["insufficient squat depth"],
            )
            return info, dict(qpos=np.zeros(2)) if good else None

        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve() / "library"
            args = [str(root), "--count", "1", "--workers", "1"]
            self.enterContext(patch.object(library, "source", return_value=None))
            self.enterContext(
                patch.object(
                    library, "identity", side_effect=lambda a, plan: dict(plan=plan)
                )
            )
            self.enterContext(
                patch.object(
                    library,
                    "Budget",
                    side_effect=lambda *a, **kw: Budget(*a, reserve=1, **kw),
                )
            )
            self.enterContext(patch.object(library, "fit", side_effect=simulate))
            self.assertEqual(
                library.generate(p.parse_args([*args, "--attempts", "6"])), 2
            )
            self.assertEqual(seen, list(range(6)))
            args.append("--resume")
            self.assertEqual(
                library.generate(
                    p.parse_args([*args, "--attempts", "32", "--depth-tries", "32"])
                ),
                2,
            )
            self.assertEqual(seen, list(range(32)))
            self.assertFalse(list(root.glob("*.npz")))
            self.assertEqual(library.generate(p.parse_args(args)), 0)
            self.assertEqual(seen, list(range(33)))
            report = json.loads((root / "catalogue.json").read_text())
            self.assertEqual((report["deep_targets"], report["deep_hits"]), (1, 0))
            self.assertEqual(report["fallback_slots"], [0])
            self.assertEqual(report["below_target_slots"], [0])
            self.assertEqual(catalogue(root)[0]["metrics"]["achieved"], "parallel")
            self.assertEqual(library.generate(p.parse_args(args)), 0)
            self.assertEqual(seen, list(range(33)))


class OrderedCandidates(unittest.TestCase):
    @staticmethod
    def reverse(fn, queue, workers):
        # Model an expensive earlier attempt finishing after a later success.
        while queue:
            size = len(queue)
            if size > workers:
                raise AssertionError("Overcommitted the worker pool")
            results = [fn(queue.popleft()) for _ in range(size)]
            yield from reversed(results)

    def drive(self, groups, workers, hits):
        from motionlab.infra.workers import ordered_search

        sent, saved, stats = [], [], {}
        gates = {key: ends[0] for key, _, ends in groups}

        def request(key, attempt):
            sent.append((key, attempt))
            return (key, attempt, (key, attempt) in hits)

        with patch("motionlab.infra.workers.bounded_map", self.reverse):
            for key, index, success in ordered_search(
                lambda x: x,
                groups,
                workers,
                request=request,
                identify=lambda x: x,
                stats=stats,
            ):
                if index < gates[key]:
                    self.assertFalse(any(k == key and i >= gates[key] for k, i in sent))
                saved.append((key, index))
        self.assertEqual(stats["computed"], len(sent))
        self.assertEqual(stats["published"], len(saved))
        self.assertEqual(stats["discarded"], len(sent) - len(saved))
        self.assertLessEqual(stats["peak_per_group"], workers)
        self.assertEqual(len(sent), len(set(sent)))
        return sent, saved, stats

    def test_speculative_hits_commit_earliest_and_never_cross_depth_barrier(self):
        sent, saved, stats = self.drive([(12, 28, (32, 40))], 8, {(12, 30), (12, 31)})
        self.assertEqual(sent, [(12, i) for i in range(28, 32)])
        self.assertEqual(saved, [(12, i) for i in range(28, 31)])
        self.assertEqual(stats["discarded"], 1)
        sent, saved, _ = self.drive([(12, 29, (32, 40))], 4, {(12, 34)})
        self.assertEqual(saved, [(12, i) for i in range(29, 35)])
        self.assertEqual(sent[:3], [(12, i) for i in range(29, 32)])

    def test_mixed_groups_match_sequential_prefix_with_resume(self):
        groups = [
            (12, 5, (32, 40)),
            (31, 1, range(2, 7)),
            (6, 0, (32, 40)),
            (9, 34, (32, 40)),
            (1, 1, (1,)),
        ]
        hits = {(12, 12), (12, 14), (31, 3), (6, 0), (9, 35)}
        _, ref, _ = self.drive(groups, 1, hits)
        for workers in (2, 4, 8):
            _, saved, _ = self.drive(groups, workers, hits)
            self.assertEqual(sorted(saved), sorted(ref))
            for k, _, _ in groups:
                self.assertEqual(
                    [i for g, i in saved if g == k], [i for g, i in ref if g == k]
                )

    def test_hundred_techniques_at_original_depth(self):
        from motionlab.data.reference_plan import depth_budget

        plan = dict(PLAN, depth_tries=100)
        self.assertEqual(attempt_limit(12, None, depth_budget(plan)), 108)
        self.assertEqual(attempt_limit(12, 12, depth_budget(plan)), 12)
        cases = [proposal(plan, 12, i) for i in range(100)]
        self.assertEqual(len({c["depth"] for c in cases}), 1)
        self.assertEqual(
            len(
                {
                    (
                        c["width"],
                        c["toe"],
                        c["arms"],
                        tuple(c["clock_cs"]),
                        c["shin"],
                        c["rise"],
                    )
                    for c in cases
                }
            ),
            100,
        )
        self.assertTrue(all(not c["fallback"] and c["seek_contact"] for c in cases))
        self.assertTrue(proposal(plan, 12, 100)["fallback"])
        for i in range(FULL_DEPTH_TRIES):
            self.assertEqual(cases[i], proposal(PLAN, 12, i))
        for n in (0, 2, 31, 992, True, 35.5):
            with self.assertRaises(ValueError):
                depth_budget(dict(plan, depth_tries=n))
        sent, saved, stats = self.drive([(12, 0, (100, 108))], 4, {(12, 99)})
        self.assertEqual(len(sent), 100)
        self.assertEqual(sent, saved)
        self.assertEqual(stats["peak_per_group"], 4)

    def test_slow_first_success_limits_work_started_in_advance(self):
        from motionlab.infra.workers import ordered_search

        def last_first(fn, queue, workers):
            while queue:
                first = queue.popleft()
                while queue:
                    yield fn(queue.popleft())
                yield fn(first)

        for hit in (0, 99):
            stats = {}
            with patch("motionlab.infra.workers.bounded_map", last_first):
                result = list(
                    ordered_search(
                        lambda x: x,
                        [(0, 0, (100,))],
                        4,
                        request=lambda k, i: (k, i, i == hit),
                        identify=lambda x: x,
                        stats=stats,
                    )
                )
            self.assertEqual([i for k, i, s in result], list(range(hit + 1)))
            self.assertEqual(stats["computed"], 8 if hit == 0 else 100)

    def test_ordered_resume_parallelism_and_recipe_are_independent(self):
        p = argparse.ArgumentParser()
        library.arguments(p)
        self.enterContext(patch.object(library, "source", return_value=None))
        self.enterContext(
            patch.object(
                library, "identity", side_effect=lambda opts, plan: dict(plan=plan)
            )
        )
        self.enterContext(
            patch.object(
                library,
                "Budget",
                side_effect=lambda *a, **k: Budget(*a, reserve=1, **k),
            )
        )
        self.enterContext(patch("motionlab.infra.workers.bounded_map", self.reverse))
        seen = []

        def fake_fit(job):
            case = job[0]
            seen.append(case["attempt"])
            self.assertFalse(case["fallback"])
            hit = case["attempt"] >= 34
            metrics = {"achieved": "below" if hit else "partial"}
            self.assertEqual(depth_check(case, metrics), hit)
            return dict(
                case=case,
                schema=SCHEMA,
                worker_s=0.0,
                metrics=metrics,
                reasons=[] if hit else ["insufficient squat depth"],
            ), dict(qpos=np.arange(3)) if hit else None

        self.enterContext(patch.object(library, "fit", side_effect=fake_fit))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp).resolve() / "check"
            args = [str(root), "--count", "1"]
            self.assertEqual(
                library.generate(
                    p.parse_args(
                        [
                            *args,
                            "--attempts",
                            "32",
                            "--depth-tries",
                            "100",
                            "--workers",
                            "4",
                        ]
                    )
                ),
                2,
            )
            self.assertEqual(seen, list(range(32)))
            args += ["--resume", "--workers", "2"]
            with self.assertRaisesRegex(ValueError, "dataset version"):
                library.generate(p.parse_args([*args, "--depth-tries", "64"]))
            self.assertEqual(library.generate(p.parse_args(args)), 0)
            self.assertEqual(seen, list(range(36)))
            self.assertEqual(catalogue(root)[0]["case"]["attempt"], 34)
            self.assertEqual(len(list(root.glob("trial-*"))), 35)
            contents = (root / "catalogue.json").read_bytes()
            self.assertEqual(library.generate(p.parse_args(args)), 0)
            self.assertEqual((root / "catalogue.json").read_bytes(), contents)
            self.assertEqual(seen, list(range(36)))
