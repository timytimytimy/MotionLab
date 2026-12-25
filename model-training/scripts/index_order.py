"""Factorial decomposition with Rodrigues rotations and endpoint virtual work."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from intrinsic_map import MAP, arms, axes, donor, split_model
from native_report import save


def rotation(axis, q):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def torque(axis, q, order, ends, via):
    R = np.eye(3)
    axes_now = np.zeros((2, 3))
    for i in order:
        axes_now[i] = R @ axis[i]
        R = R @ rotation(axis[i], q[i])
    tip = ends @ R.T
    pull = via - tip
    return (
        1000 * np.cross(tip, pull / np.linalg.norm(pull, axis=1)[:, None]) @ axes_now.T
    )


def experiment(folder):
    ref, _ = donor(folder)
    host = split_model(ref)
    d, e = mj.MjData(host), mj.MjData(ref)
    mj.mj_forward(host, d)
    mj.mj_forward(ref, e)
    mapping = axes(host, d, ref, e)
    names = ["mcp2_flexion", "mcp2_abduction"]
    i, j, s, low, high, _ = map(list, zip(*(mapping[n] for n in names)))
    assert i[0] < i[1] and j[0] > j[1] and s == [1, 1]
    mats = [host.jnt_axis[i], ref.jnt_axis[j]]
    ends = np.array([host.site(h + "-P3").pos for h in MAP["RI2"]])
    via = np.array(
        [host.site(h + "-P2").pos - host.body("2proxph_r").pos for h in MAP["RI2"]]
    )
    assert np.all(host.jnt_pos[i] == 0)
    ids = [host.tendon(h).id for h in MAP["RI2"]]
    src = [ref.tendon(h + "_tendon").id for h in MAP["RI2"]]
    tests = []
    for flex in np.linspace(low[0], high[0], 19):
        for abd in np.linspace(low[1], high[1], 13):
            q = np.array([flex, abd])
            d.qpos[host.jnt_qposadr[i]] = q
            e.qpos[ref.jnt_qposadr[j]] = q
            mj.mj_forward(host, d)
            mj.mj_forward(ref, e)
            a = arms(host, d, ids, i)
            b = arms(ref, e, src, j)
            vals = [
                torque(mat, q, order, ends, via)
                for mat in mats
                for order in [(0, 1), (1, 0)]
            ]
            np.testing.assert_allclose(vals[0], a, atol=1e-10, rtol=0)
            np.testing.assert_allclose(vals[-1], b, atol=1e-10, rtol=0)
            tests.append(np.array(vals) - b)
    err = np.array(tests)
    for k, case in enumerate(["original", "order_only", "axes_only", "both"]):
        for p, head in enumerate(MAP["RI2"]):
            for j, name in enumerate(names):
                x = err[:, k, p, j]
                yield dict(
                    case=case,
                    head=head,
                    joint=name,
                    N=len(x),
                    max_mm=max(abs(x)),
                    rms_mm=np.sqrt(np.mean(x * x)),
                )


if __name__ == "__main__":
    save(Path(sys.argv[2]), "order", list(experiment(Path(sys.argv[1]))))
