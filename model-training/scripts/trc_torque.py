"""Cross-check T12 gravity from mass centres and moment arms from path lengths."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from native_report import save
from trc_capacity import Captured, Static, probe


class Torque(Static):
    def load_start(self, m, d):
        self.m = m
        super().load_start(m, d)

    def support(self, d, P, *args):
        super().support(d, P, *args)
        self.q = d.qpos.copy()

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        m = self.m
        d = mj.MjData(m)
        axis = "T12_L1_FE"
        j = list(axes).index(axis)
        acts = [m.actuator(n).id for n in names[:416]]
        tens = [m.tendon(n).id for n in names[416:]]

        def sample(x):
            d.qpos[:] = self.q
            d.joint(axis).qpos[0] += x
            mj.mj_fwdPosition(m, d)
            self.routes.apply(m, d)
            U = -m.body_mass * (d.xipos @ m.opt.gravity)
            return U, np.r_[d.actuator_length[acts], d.ten_length[tens]]

        np.testing.assert_allclose(sample(0)[1], lengths, rtol=0, atol=1e-8)
        np.testing.assert_allclose(self.Q[6 + j], 0, atol=1e-10)
        checks = []
        for h in (1e-5, 1e-6):
            u, l = sample(h)
            v, k = sample(-h)
            g = (u - v) / (2 * h)
            arm = (k - l) / (2 * h)
            np.testing.assert_allclose(g.sum(), self.gravity[6 + j], atol=1e-6, rtol=0)
            np.testing.assert_allclose(arm, A[j], atol=1e-6, rtol=0)
            checks.append(max(abs(arm - A[j])))
        base = arm @ lo
        gain = arm * (hi - lo)
        best = base + np.maximum(gain, 0).sum()
        self.result = {
            "gravity_Nm": g.sum(),
            "passive_Nm": self.passive[6 + j],
            "at_min_Nm": base,
            "positive_gain_Nm": best - base,
            "ceiling_Nm": best,
            "shortfall_Nm": g.sum() - self.passive[6 + j] - best,
            "peak_arm_difference_m": max(checks),
        }
        raise Captured()


if __name__ == "__main__":
    folder, lib, source, dest = sys.argv[1:]
    rows = []
    for i, f in enumerate([240, 654, 1080, 1496, 1911], 1):
        audit = Torque()
        try:
            probe(
                Path(folder), lib, Path(source) / f"dev01_{i}.npz", f, 0.5, audit=audit
            )
        except Captured:
            rows.append(dict(frame=f, **audit.result))
        else:
            raise RuntimeError("missing probe")
    save(Path(dest), "torque", rows)
