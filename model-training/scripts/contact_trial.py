"""First divergence with all joints and limits enabled. Never fall back silently."""

import json
import sys
from pathlib import Path

from contact_reference import corrected
from physics_probe import Body, Probe


def trial(folder, lib, ms):
    b = Body(folder, lib, True)
    audit = Probe(b)
    nit = []

    def solve(H, rhs, D, gap, cones):
        v, z, count = corrected(H, rhs, D, gap, cones, 2 * len(b.ex.names))
        nit.append(count)
        return v, z

    status = "completed"
    try:
        b.run(
            ms,
            True,
            True,
            100,
            activation_mode="feedback",
            contact_solver=solve,
            audit=audit,
        )
    except RuntimeError as err:
        if str(err) != "friction fixed point did not converge":
            raise
        status = "nonconverged"
    return dict(
        status=status,
        ms=ms,
        solved=len(nit),
        last_ms=(len(nit) - 1) * ms if nit else None,
        max_iterations=max(nit, default=None),
        gap_mm=audit.gap * 1000,
        peak_error_J=audit.error,
        missed=audit.missed,
    )


if __name__ == "__main__":
    for ms in [1, 0.5]:
        print(json.dumps(trial(Path(sys.argv[1]), sys.argv[2], ms)), flush=True)
