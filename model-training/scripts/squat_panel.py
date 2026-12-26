"""Evaluate independent native resets without perturbing archived teacher weights."""

import argparse
import json
from pathlib import Path

import numpy as np
from squat_tracking import compare


def evaluate(checkpoint, clip):
    meta = json.loads((checkpoint.parent / "results.json").read_text())
    with np.load(clip) as z:
        return compare(checkpoint, z, relative=meta["relative"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("clip", type=Path)
    a = p.parse_args()
    print(json.dumps(evaluate(a.checkpoint, a.clip)))
