"""One-way force replay on captured host lengths. The 1% control is a separate ablation."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from family_replay import build
from native_report import save


def compare(folder, lib, file):
    with np.load(file) as raw:
        a = raw["samples"]
        names = raw["names"]
    assert a.shape == (501, 5, 416)
    rig, groups, c, ids, _, donor = build(folder, lib, False, a)
    np.testing.assert_array_equal(names, c.names)
    np.testing.assert_allclose(np.ptp(a[:, 1], axis=0), 0)
    u = a[0, 1].copy()
    u[ids] = np.maximum(u[ids], 0.01)
    s = rig.initSystem()
    for i, group in zip(ids, groups):
        for _, act, _ in group:
            act.setActivation(s, float(u[i]))
    rig.equilibrateMuscles(s)
    manager = os.Manager(rig)
    manager.setIntegratorAccuracy(1e-8)
    manager.initialize(s)
    fiber = c.t["lopt"].copy()
    for _ in range(1000):
        fiber, _, _ = c.step(a[0, 0], fiber, u, 0.001)
    ref = []
    dn = []
    for k in range(501):
        st = manager.integrate(k * 0.001) if k else s
        rig.realizeDynamics(st)
        obs = np.array(
            [
                [
                    [x.getLength(st), x.getActivation(st), x.getTendonForce(st)]
                    for _, x, _ in g
                ]
                for g in groups
            ]
        )
        np.testing.assert_allclose(
            obs[:, :, 0], np.repeat(a[k, 0, ids, None], 3, axis=1), rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            obs[:, :, 1], np.repeat(u[ids, None], 3, axis=1), rtol=0, atol=1e-7
        )
        fiber, f, _ = c.step(a[k, 0], fiber, u, 0.001)
        dn.append(f[ids])
        ref.append(obs[:, :, 2])
    for j, i in enumerate(ids):
        y = np.array(dn)[:, j]
        for h, (label, _, _) in enumerate(groups[j]):
            x = np.array(ref)[:, j, h]
            err = (y - x) / c.t["fmax"][i]
            yield dict(
                name=names[i],
                reference=label,
                observed_activation=a[0, 1, i],
                control=u[i],
                observed_peak_N=max(a[:, 3, i]),
                dn_peak_N=max(y),
                ref_peak_N=max(x),
                control_effect_N=max(abs(y - a[:, 3, i])),
                peak_fraction=max(abs(err)),
                rms_fraction=np.sqrt(np.mean(err**2)),
            )


if __name__ == "__main__":
    save(
        Path(sys.argv[4]),
        "observed",
        list(compare(Path(sys.argv[1]), sys.argv[2], sys.argv[3])),
    )
