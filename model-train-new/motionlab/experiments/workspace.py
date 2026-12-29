"""Run-owned rolling snapshots. Shared datasets and other runs are never candidates."""

import io
import json
import os
from pathlib import Path
import re
from contextlib import contextmanager
import time

from motionlab.infra.storage import (
    Budget,
    GiB,
    digest,
    directory_sync,
    exclusive,
    safe_file,
)

INDEX = "rolling.json"
PATTERN = re.compile(r"resume-[0-9]{9}\.pt")
MIB = 1 << 20


def _json(value):
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            default=lambda v: v.item(),
        )
        + "\n"
    ).encode()


@contextmanager
def workdir(directory, *, reserve=10 * GiB, limit=4 * GiB, resume=False, peak=MIB):
    """Exclusively own one output directory. Never adopt unknown files."""
    root = Path(directory).absolute()
    if root != root.resolve() or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]*", root.name
    ):
        raise ValueError("Expected an unaliased experiment directory")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    budget = Budget(root, reserve=reserve, limit=limit)
    with exclusive(root / ".owner.lock", wait=False):
        active = root / ".active"
        for p in (active, root / ".keep", root / "retention.json"):
            if p.exists() or p.is_symlink():
                raise ValueError(f"Protected or already active: {p}")
        info = budget.check(peak)
        active.write_text(f"{os.getpid()}\n")
        try:
            session = Run(budget, resume)
            session.event("open", **info, reserve=reserve, limit=limit)
            yield session
        finally:
            active.unlink(missing_ok=True)
            directory_sync(root)


class Run:
    def __init__(self, budget, resume):
        self.disk = budget
        self.root = budget.root
        self.index = dict(version=1, saved=[], removed=0, best=None)
        if resume:
            index = self.root / INDEX
            safe_file(index)
            self.index = json.loads(index.read_text())
            if self.index.get("version") != 1 or not self.index["saved"]:
                raise ValueError("Unknown or empty resume index")
            last = -1
            names = set()
            for item in self.index["saved"]:
                if (
                    not PATTERN.fullmatch(item["name"])
                    or item["step"] <= last
                    or item["name"] != f"resume-{item['step']:09}.pt"
                ):
                    raise ValueError("Unexpected resume entry")
                last = item["step"]
                names.add(item["name"])
                self._verify(item)
            if self.index["best"] is not None and self.index["best"] not in names:
                raise ValueError("Missing protected best checkpoint")

    def event(self, event, **record):
        """Compact append-only audit, accounted for in the same cap."""
        payload = _json(dict(event=event, ts=time.time(), **record))
        path = self.root / "space.jsonl"
        with exclusive(self.disk.lock):
            self.disk.check(len(payload))
            if path.exists() or path.is_symlink():
                safe_file(path)
            with path.open("ab") as f:
                f.write(payload)
                f.flush()
                os.fsync(f.fileno())

    def json(self, name, record, *, replace=False):
        data = _json(record)
        return self.disk.publish(
            name, len(data), lambda f: f.write(data), replace=replace
        )

    def csv(self, name, rows, *, replace=False):
        import csv

        text = io.StringIO(newline="")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(text, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        data = text.getvalue().encode()
        return self.disk.publish(
            name, len(data), lambda f: f.write(data), replace=replace
        )

    def arrays(self, name, **arrays):
        import numpy as np

        if not arrays or any(np.asarray(a).dtype.hasobject for a in arrays.values()):
            raise ValueError("Need numeric sample arrays")
        bound = sum(np.asarray(v).nbytes + 8192 for v in arrays.values())

        def validate(p):
            with np.load(p, allow_pickle=False) as saved:
                if set(saved.files) != set(arrays) or any(
                    not np.array_equal(saved[k], a, equal_nan=True)
                    for k, a in arrays.items()
                ):
                    raise ValueError("Corrupt sample shard")

        return self.disk.publish(
            name, bound, lambda f: np.savez(f, **arrays), validate=validate
        )

    def _verify(self, item):
        p = self.root / item["name"]
        if digest(p) != item["sha256"] or p.stat().st_size != item["bytes"]:
            raise ValueError("Owned checkpoint changed, refusing rotation")
        return p

    def latest(self):
        return self._verify(self.index["saved"][-1])

    def snapshot(self, step, record, *, bound, validate, best=False):
        """Keep the two newest verified resumes and the best. No glob deletion."""
        import torch

        if (
            not isinstance(step, int)
            or not 0 <= step <= 999999999
            or self.index["saved"]
            and step <= self.index["saved"][-1]["step"]
        ):
            raise ValueError("Checkpoint sequence must strictly increase")
        if (self.root / ".keep").exists() or (self.root / ".keep").is_symlink():
            raise ValueError("Pinned writer")
        name = f"resume-{step:09}.pt"

        def verify(path):
            validate(torch.load(path, map_location="cpu", weights_only=True))

        checksum = self.disk.publish(
            name, bound, lambda f: torch.save(record, f), validate=verify
        )
        item = dict(
            step=step,
            name=name,
            bytes=(self.root / name).stat().st_size,
            sha256=checksum,
        )
        saved = self.index["saved"] + [item]
        keep = name if best else self.index["best"]
        discard = [v for v in saved[:-2] if v["name"] != keep]
        # Never drop an old generation before the next index is durable.
        for old in discard:
            self._verify(old)
        self.index.update(best=keep, saved=[v for v in saved if v not in discard])
        self.json(INDEX, self.index, replace=True)
        for old in discard:
            if (self.root / ".keep").exists() or (self.root / ".keep").is_symlink():
                raise ValueError("Pinned during rotation")
            self._verify(old).unlink()
            directory_sync(self.root)
            self.index["removed"] += old["bytes"]
            self.event("rotated", **old)
        if discard:
            self.json(INDEX, self.index, replace=True)
        self.event("checkpoint", **item, free=self.disk.check(0)["free"])
        return checksum
