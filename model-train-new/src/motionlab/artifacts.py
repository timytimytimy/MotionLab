"""Atomic checkpoint publication and portable experiment records."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(record, path):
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
