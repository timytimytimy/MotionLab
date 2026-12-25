"""Paired impulse response, no policy or reward optimization."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from excitation import Excitation
from joint_start import Joint
from native_contact import native
from native_report import save
from shoulder_seed import Transfer


def replay(folder, lib, ms, drive=None):
    samples = []
    groups = {}

    def watch(t, b, d, a, s, f):
        if not samples:
            names.extend(b.case.names)
            for k in ("HINGE", "SLIDE"):
                groups[k] = b.m.jnt_qposadr[
                    b.m.jnt_type == getattr(mj.mjtJoint, "mjJNT_" + k)
                ]
            assert b.m.nq == len(d.qpos)
        samples.append((a.copy(), f.copy(), d.qpos.copy()))

    names = []
    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        30,
        Joint(folder),
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        muscle_observer=watch,
        excitation=drive,
    )
    if result["trace"][-1][0] != 30:
        raise ValueError("early stop")
    return names, groups, tuple(map(np.array, zip(*samples)))


def probe(folder, lib, ms):
    names, groups, (a, f, q) = replay(folder, lib, ms)
    for name in ("hold", "vaslat_r", "RI2"):
        commands = np.tile(a[0], (3, 1))
        if name != "hold":
            idx = names.index(name)
            commands[1, idx] = 1.0 if commands[1, idx] < 0.5 else 0.0
        policy = Excitation(names[::-1], commands[:, ::-1], 0.01)
        n, _, (u, g, p) = replay(folder, lib, ms, policy)
        np.testing.assert_array_equal(n, names)
        np.testing.assert_array_equal(policy.history, u)
        changed = np.flatnonzero(np.any(u != a, axis=0))
        np.testing.assert_array_equal(changed, [] if name == "hold" else [idx])
        onset = round(10 / ms) + 1
        for x, y in [(a, u), (f, g), (q, p)]:
            np.testing.assert_array_equal(x[:onset], y[:onset])
        if name == "hold":
            np.testing.assert_array_equal(f, g)
            np.testing.assert_array_equal(q, p)
        else:
            if (
                not np.any(p != q)
                or not np.any(g != f)
                or u[onset, idx] == a[onset, idx]
            ):
                raise ValueError("missing response")
        yield dict(
            ms=ms,
            command=name,
            changed=len(changed),
            first_ms=ms * np.flatnonzero(np.any(u != a, axis=1))[0]
            if changed.size
            else None,
            peak_activation_delta=np.max(abs(u - a)),
            peak_force_delta_N=np.max(abs(g - f)),
            root_delta_mm=1000 * np.max(np.linalg.norm((p - q)[:, :3], axis=1)),
            hinge_delta_rad=np.max(abs((p - q)[:, groups["HINGE"]])),
            slide_delta_mm=1000 * np.max(abs((p - q)[:, groups["SLIDE"]])),
        )


if __name__ == "__main__":
    folder, lib, dest, ms = sys.argv[1:]
    save(Path(dest), "pulse_" + ms, list(probe(Path(folder), lib, float(ms))))
