"""Match hold, left and right excitation responses using OpenSim shoulder banks."""

import sys
from pathlib import Path

import numpy as np
from body_variant import AC, SC
from combined_drive import Combined
from joint_start import Joint
from native_contact import native
from native_report import save
from scipy.spatial.transform import Rotation
from shoulder_seed import Transfer


def run(folder, lib, ms, plan=None, *, audit=None):
    j = Joint(folder)
    control = None if plan is None else Combined(j, *plan, 0.01)
    names = []
    tracks = []
    effort = []

    def record(ex, d, t):
        if audit is not None:
            audit.before(ex, d, t)
        m = ex.m
        effort.append(
            np.array(
                [
                    [
                        d.qfrc_applied[m.joint(key + "_" + side).dofadr[0]]
                        for key in SC + AC
                    ]
                    for side in "rl"
                ]
            )
        )

    def observe(t, b, d, a, state, f):
        if not names:
            names.extend(b.case.names + list(j.forces))
        if audit is not None:
            audit.frame(d)
        base = d.body("torso")
        pose = []
        for side in "rl":
            blade = d.body("scapula_" + side)
            pose.append(
                base.xmat.reshape(3, 3).T
                @ np.column_stack((blade.xmat.reshape(3, 3), blade.xpos - base.xpos))
            )
        tracks.append(pose)

    result = native(
        folder,
        lib,
        ms,
        "elliptic",
        30,
        j,
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        muscle_observer=observe,
        before_step=record,
        observer=None if audit is None else audit.after,
        excitation=control,
    )
    if result["trace"][-1][0] != 30:
        raise ValueError("early stop")
    return (
        names,
        j.activation,
        np.array(tracks),
        np.array(effort),
        np.array(result["qpos"]),
        None if control is None else np.array(control.history),
    )


def trial(folder, lib, ms):
    names, start, ref, tau0, q, _ = run(folder, lib, ms)
    for name in ("hold", "probe_TrapeziusScapula_M_r", "probe_TrapeziusScapula_M_l"):
        u = np.tile(start, (3, 1))
        changes = []
        if name != "hold":
            idx = names.index(name)
            changes = [idx]
            u[1, idx] = 0.0 if start[idx] > 0.5 else 1.0
        n, v, tracks, tau, x, hist = run(folder, lib, ms, (names[::-1], u[:, ::-1]))
        np.testing.assert_array_equal(names, n)
        np.testing.assert_array_equal(start, v)
        np.testing.assert_array_equal(
            np.flatnonzero(np.any(hist != start, axis=0)), changes
        )
        np.testing.assert_array_equal(x[:11], q[:11])
        if name == "hold":
            np.testing.assert_array_equal(x, q)
        elif not np.any(x != q):
            raise ValueError("no response")
        diff = tracks[:, :, :, :3] @ ref[:, :, :, :3].swapaxes(-1, -2)
        angle = (
            np.rad2deg(Rotation.from_matrix(diff.reshape(-1, 3, 3)).magnitude())
            .reshape(-1, 2)
            .max(axis=0)
        )
        delta = (
            np.linalg.norm(tracks[:, :, :, 3] - ref[:, :, :, 3], axis=-1).max(axis=0)
            * 1000
        )
        if changes and angle["rl".index(name[-1])] <= 0:
            raise ValueError("no local rotation")
        if not changes:
            np.testing.assert_array_equal(tracks, ref)
        signal = np.linalg.norm(tau - tau0, axis=2)
        peaks = np.max(signal, axis=0)
        first = np.flatnonzero(signal.max(axis=1) > 1e-10)
        pair = signal[first[0]] if len(first) else np.zeros(2)
        if changes and not len(first):
            raise ValueError("no applied torque")
        yield dict(
            first_torque_ms=ms * first[0] if len(first) else None,
            first_r_Nm=pair[0],
            first_l_Nm=pair[1],
            peak_r_Nm=peaks[0],
            peak_l_Nm=peaks[1],
            scap_r_deg=angle[0],
            scap_l_deg=angle[1],
            scap_r_mm=delta[0],
            scap_l_mm=delta[1],
            step_ms=ms,
            channel=name,
            changed=len(changes),
            peak_activation_delta=np.max(abs(hist - start)),
            first_ms=ms * np.flatnonzero(np.any(hist != start, axis=1))[0]
            if changes
            else None,
            root_delta_mm=1000 * np.max(np.linalg.norm((x - q)[:, :3], axis=1)),
        )


if __name__ == "__main__":
    folder, lib, dest, ms = sys.argv[1:]
    save(Path(dest), "shoulder_" + ms, list(trial(Path(folder), lib, float(ms))))
