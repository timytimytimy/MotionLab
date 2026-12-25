"""Local-only probes under matched starts. These files are never training releases."""

import os
import sys
from pathlib import Path

import numpy as np
from body_session import Session
from wm_activation import Activation
from wm_window import Trace


def run(folder, lib, seed, path):
    s = Session(
        folder,
        lib,
        1,
        32,
        squat=True,
        fiber_start=os.environ.get("ML_FIBER_START", "legacy"),
    )
    u = s.reset()["activation"]
    np.testing.assert_array_equal(
        np.flatnonzero(s.live.boundary[1].model.jnt_type == 2),
        [99, 100, 105, 106, 113, 114, 119, 120, 127, 128],
    )
    rng = np.random.default_rng(seed)
    layer = Activation(s.live)
    log = Trace(s)
    for _ in range(32):
        # Random small bounded excitations without changing muscle properties.
        a = u * 0.98 + 0.02 * rng.random(436)
        log.step(a)
    x, action, impulse = next(log.windows(32))
    np.savez_compressed(
        path,
        x=x,
        action=action,
        impulse=impulse,
        model=log.model,
        compliant=log.compliant,
        seed=seed,
        params=layer.parameters_si.numpy(),
        names=s.names,
        allow_training=False,
    )
    print(seed, x[-1, 2] - x[0, 2], impulse.min(), impulse.max())


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4])
