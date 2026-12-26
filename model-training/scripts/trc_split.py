"""Audit projected spinal torque on the same poses with two finite differences."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from trc_capacity import Captured, probe
from trc_torque import Torque


class Split(Torque):
    def support(self, d, P, *args):
        super().support(d, P, *args)
        self.P = P.copy()

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        m = self.m
        d = mj.MjData(m)
        acts = [m.actuator(n).id for n in names[:416]]
        tens = [m.tendon(n).id for n in names[416:]]
        self.rows = []
        for axis in ["flex_extension", "axial_rotation", "T12_L1_FE"]:
            j = list(axes).index(axis)
            direction = self.P[:, 6 + j].copy()

            def sample(x, direction=direction):
                d.qpos[:] = self.q
                mj.mj_integratePos(m, d.qpos, direction, x)
                mj.mj_fwdPosition(m, d)
                self.routes.apply(m, d)
                return -m.body_mass @ (d.xipos @ m.opt.gravity), np.r_[
                    d.actuator_length[acts], d.ten_length[tens]
                ]

            np.testing.assert_allclose(sample(0)[1], lengths, rtol=0, atol=1e-8)
            errs = []
            for h in (1e-5, 1e-6):
                u, l = sample(h)
                v, k = sample(-h)
                g = (u - v) / (2 * h)
                arm = (k - l) / (2 * h)
                np.testing.assert_allclose(g, self.gravity[6 + j], atol=1e-5, rtol=0)
                errs.append(abs(arm - A[j]))
            torque = A[j] * lo
            for i in np.argsort(-abs(torque))[:8]:
                self.rows.append(
                    {
                        "axis": axis,
                        "name": names[i],
                        "length_m": lengths[i],
                        "low_N": lo[i],
                        "high_N": hi[i],
                        "lever_m": A[j, i],
                        "min_control_Nm": torque[i],
                        "total_min_Nm": torque.sum(),
                        "worst_fd_m": np.max(errs),
                        "fd_error_m": max(e[i] for e in errs),
                    }
                )
        raise Captured()


if __name__ == "__main__":
    folder, lib, source, dest, label = sys.argv[1:]
    rows = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Split()
        try:
            probe(
                Path(folder), lib, Path(source) / f"dev01_{i}.npz", f, 0.5, audit=audit
            )
        except Captured:
            rows.extend(dict(frame=f, **r) for r in audit.rows)
            print(f, audit.rows[0], flush=True)
        else:
            raise RuntimeError("missing probe")
    save(Path(dest), "split_" + label, rows)
