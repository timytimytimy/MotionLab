"""Probe the standard-body donor for the transfer study."""

import argparse
import time
from pathlib import Path
import numpy as np
from motionlab.data.artifacts import store, sha
from motionlab.data.examples import provenance
from motionlab.experiments.guided import load_controller
from motionlab.data.branch_response import measure


def main():
    parser = argparse.ArgumentParser()
    for name in ["web", "weights", "out"]:
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.001)
    args = parser.parse_args()
    t = time.perf_counter()
    m, x, _, _ = load_controller(args.web, args.weights)
    src = args.weights.parent / "native.npz"
    with np.load(src, allow_pickle=False) as file:
        run = dict(file)
    args.out.mkdir(exist_ok=False, parents=True)
    record, steps = measure(m, x, run, args.horizon, args.threads, args.eps)
    np.savez(args.out / "responses.npz", **record)
    summary = dict(
        physics=provenance(m),
        source=sha(src),
        policy=sha(args.weights),
        horizon=args.horizon,
        eps=args.eps,
        steps=steps,
        elapsed=time.perf_counter() - t,
    )
    store(args.out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
