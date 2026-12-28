"""Compare the same complete serial and native training run, including checkpoint checks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from motionlab.experiments.studies._shared.mix_plan import UPDATES
from motionlab.experiments.studies._shared.tracking import save


def benchmark(serial, native, out, *, native_reference=False):
    timings = []
    trials = []
    for folder in (serial, native):
        info = json.loads((folder / "summary.json").read_text())
        records = [
            json.loads(line)
            for line in (folder / "train.jsonl").read_text().splitlines()
        ]
        if (
            len(records) != UPDATES
            or info["steps"] != 1280 * UPDATES
            or not info.get("cycle")
        ):
            raise ValueError(f"Incomplete or wrong run: {folder}")
        row = {k: info[k] for k in ("seed", "threads", "steps", "seconds")}
        for key in ("sample_s", "update_s"):
            row[key] = sum(r.pop(key) for r in records)
        for r in records:
            r.pop("elapsed_s")
        row["total_steps_s"] = row["steps"] / row["seconds"]
        row["sample_steps_s"] = row["steps"] / row["sample_s"]
        timings.append(row)
        info.pop("threads")
        info.pop("seconds")
        trials.append((info, records))
    if (
        trials[0] != trials[1]
        or bool(timings[0]["threads"]) != native_reference
        or not timings[1]["threads"]
    ):
        raise ValueError("Mismatched runs or training results")
    for name in ("warm.pt", "web.npz"):
        if (serial.parent / name).read_bytes() != (native.parent / name).read_bytes():
            raise ValueError("Different initial data")
    for j in range(4, UPDATES + 1, 4):
        key = f"step{j}" if j != UPDATES else "final"
        a, b = [
            torch.load(path / (key + ".pt"), weights_only=True, map_location="cpu")[
                "policy"
            ]
            for path in (serial, native)
        ]
        if set(a) != set(b) or not all(torch.equal(a[k], b[k]) for k in a):
            raise ValueError(f"Model mismatch at {key}")
        with (
            np.load(serial / (key + ".npz")) as x,
            np.load(native / (key + ".npz")) as y,
        ):
            for k in x.files:
                np.testing.assert_array_equal(x[k], y[k])
    save(out, timings[1:] if native_reference else timings)
    return timings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("serial", "native", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument(
        "--native-reference",
        action="store_true",
        help="Compare to a prior native run and emit only the new timing",
    )
    print(benchmark(**vars(parser.parse_args())))
