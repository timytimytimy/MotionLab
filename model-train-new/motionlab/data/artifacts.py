"""Atomic checkpoint publication and portable experiment records."""

import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(record, path):
    # Opt-in for existing training jobs. Never rotate legacy named checkpoints:
    # external evaluators or pending comparisons may still need them.
    if "MOTIONLAB_MIN_FREE_BYTES" in os.environ:
        from motionlab.infra.storage import Budget, GiB

        folder = Path(path).absolute().parent
        guard = Budget(
            folder,
            reserve=int(os.environ["MOTIONLAB_MIN_FREE_BYTES"]),
            limit=int(os.environ.get("MOTIONLAB_RUN_BYTES", 4 * GiB)),
        )
        size = int(os.environ.get("MOTIONLAB_FILE_BYTES", GiB))
        guard.publish(
            Path(path).name, size, lambda f: torch.save(record, f), replace=True
        )
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            torch.save(record, f)
            f.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def store(path, data):
    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=lambda n: n.item(),
            allow_nan=False,
        )
        + "\n"
    )


def write_csv(output, rows):
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
