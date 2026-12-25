"""Isolate the source of initialization residuals before closed-loop tests."""

import json

import numpy as np
from body_cpu import fixture, independent
from body_variant import lat_reference, mobilize, release
from standing_cpu import controller, fit, trial


def cases():
    for mode in ("lat", "spine", "scapula", "combined"):
        spec = fixture()
        if mode in ("spine", "combined"):
            mobilize(spec)
        if mode in ("scapula", "combined"):
            release(spec)
        m = spec.compile()
        if mode in ("lat", "combined"):
            lat_reference(m)
        d, r = fit(m)
        axes = [f"root_{i}" for i in range(6)] + [
            m.joint(i).name for i in independent(m)
        ]
        result, _ = trial(m, d, controller(m, d))
        yield dict(
            mode=mode,
            residual={axes[i]: r[i] for i in np.argsort(-abs(r))[:6]},
            **result,
        )


if __name__ == "__main__":
    print(json.dumps(list(cases()), indent=2, allow_nan=False))
