from pathlib import Path
import tempfile
from threading import Barrier, Event
import unittest
from unittest.mock import patch
import sys

from motionlab.experiments.parallel import Job, dispatch, launch, validate
from motionlab.experiments.workspace import workdir
from motionlab.infra.storage import InsufficientSpace


def job(name, **kw):
    return Job(name=name, args=["--help"], cpu=1, gpu_mib=1, disk_mib=1, **kw)


class BoundedParallel(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.path = Path(root.name).resolve() / "study"

    def test_fits_overlap_sampling_and_follow_their_source(self):
        running = Barrier(2, timeout=4)
        fitted = Event()

        def work(j, run):
            if j.name in ("one", "two"):
                running.wait()
            if j.name == "two":
                self.assertTrue(fitted.wait(5))
            elif j.name == "fit":
                fitted.set()
            return 0

        items = [
            job("one"),
            job("two"),
            job("fit", after=["one"]),
            job("verify", after=["two", "fit"]),
        ]
        with workdir(self.path, reserve=1024) as run:
            report = dispatch(items, run, cpu=2, gpu_mib=2, execute=work)
        self.assertEqual(set(report["jobs"]), {j.name for j in items})

    def test_exclusive_resource_and_failure(self):
        called = []

        def work(j, run):
            called.append(j.name)
            return 1

        with workdir(self.path, reserve=1024) as run:
            with self.assertRaises(RuntimeError):
                dispatch(
                    [job("one"), job("two"), job("fit", after=["one"])],
                    run,
                    cpu=3,
                    gpu_mib=1,
                    execute=work,
                )
        self.assertEqual(called, ["one"])

    def test_low_disk_or_invalid_job_never_runs(self):
        for js in (
            [job("one"), job("one")],
            [job("x", after=["later"])],
            [job("conflict", module="os")],
            [job("../unsafe")],
        ):
            with self.assertRaises(ValueError):
                validate(js, 2, 2)
        with workdir(self.path, reserve=1024) as run:
            with patch("motionlab.infra.storage.shutil.disk_usage") as disk:
                disk.return_value.free = 1000
                with self.assertRaises(InsufficientSpace):
                    dispatch(
                        [job("small")],
                        run,
                        cpu=2,
                        gpu_mib=2,
                        execute=lambda *_: self.fail(),
                    )

    def test_limit_logs_and_keep_arguments_literal(self):
        with workdir(self.path, reserve=1024) as run:
            with patch(
                "motionlab.experiments.parallel.command",
                return_value=[sys.executable, "-c", "print('x'*1600000, 'END')"],
            ):
                self.assertEqual(launch(job("trace"), run), 0)
        data = (self.path / "trace.log").read_bytes()
        self.assertEqual(len(data), 1 << 20)
        self.assertTrue(data.endswith(b"END\n"))
