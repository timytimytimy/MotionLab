"""Direct observations at native force application. Also export replay inputs."""

import sys
from pathlib import Path

import numpy as np
from native_contact import native
from native_report import save
from native_shoulder import Extra


def record(folder, lib, ms):
    samples = []
    names = []

    def capture(t, b, d, act, state, F):
        if not names:
            names.extend(b.case.names)
        samples.append(
            np.array(
                [
                    d.actuator_length[b.ids],
                    act,
                    state / b.case.t["lopt"],
                    F,
                    F / b.case.t["fmax"],
                ]
            )
        )

    data = native(
        folder, lib, ms, "elliptic", 500, Extra(folder), muscle_observer=capture
    )
    assert len(samples) == round(500 / ms) + 1 and len(names) == 416
    return np.array(samples), names, data


if __name__ == "__main__":
    ms = float(sys.argv[4])
    a, names, data = record(Path(sys.argv[1]), sys.argv[2], ms)
    dst = Path(sys.argv[3])
    np.savez(
        dst.parent / ("fibers16_" + sys.argv[4]),
        samples=a,
        names=names,
        poses=data["qpos"],
    )
    result = []
    for i, n in enumerate(names):
        L, u, f, F, r = a[:, :, i].T
        result.append(
            dict(
                name=n,
                activation=u[0],
                min_m=min(L),
                max_m=max(L),
                min_fiber=min(f),
                max_fiber=max(f),
                max_N=max(F),
                max_fraction=max(r),
                peak_ms=r.argmax() * ms,
            )
        )
    save(dst, "host" + sys.argv[4], result)
