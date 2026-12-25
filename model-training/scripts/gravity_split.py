"""Segment gravity by mass Jacobians. Use the same separating direction across poses."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from knee_native import probe
from knee_witness import Captured
from native_report import save


class Mass:
    def support(self, d, P, G, x, gravity, passive):
        m = d.model
        self.names = []
        values = []
        self.mass = []
        for i in range(1, m.nbody):
            jac = np.empty((3, m.nv))
            mj.mj_jacBodyCom(m, d, jac, None, i)
            values.append(-m.body_mass[i] * (m.opt.gravity @ jac) @ P)
            self.names.append(m.body(i).name or str(i))
            self.mass.append(m.body_mass[i])
        self.rows = np.stack(values)
        np.testing.assert_allclose(self.rows.sum(0), gravity, atol=1e-8, rtol=0)
        self.gravity = gravity
        self.ext = passive + G @ x

    def __call__(self, A, lo, hi, target, names, axes, lengths):
        cuts = [
            ("thorax", ["flex_extension", "T12_L1_FE"]),
            ("shoulder", ["acromioclavicular_r2_l", "acromioclavicular_r1_l"]),
        ]
        segments = []
        rows = []
        for name, keys in cuts:
            ix = np.array([axes.index(k) for k in keys])
            q = ix + 6
            # Reconstruct the supporting edge from the same muscles at all postures.
            arms = A[ix].T
            v = arms[np.linalg.norm(arms, axis=1) > 1e-10]
            dirs = np.column_stack([-v[:, 1], v[:, 0]])
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = np.vstack([dirs, -dirs])
            # CPU64 published unit normals; select the corresponding edge, not the most favorable at each pose.
            ref = {
                "thorax": [-0.134993738, 0.990846452],
                "shoulder": [0.416859867, -0.908970765],
            }[name]
            u = dirs[np.argmax(dirs @ ref)]
            np.testing.assert_allclose(u, ref, atol=1e-7)
            g = self.rows[:, q] @ u
            for i, f in enumerate(g):
                if abs(f) > 1e-10:
                    segments.append(
                        {
                            "cut": name,
                            "body": self.names[i],
                            "kg": self.mass[i],
                            "gravity": f,
                        }
                    )
            floor = u @ A[ix] @ lo
            active = (u @ A[ix]) * (hi - lo)
            peak = np.maximum(active, 0).sum()
            rows.append(
                {
                    "cut": name,
                    "gravity": g.sum(),
                    "external": u @ self.ext[q],
                    "floor": floor,
                    "peak_increment": peak,
                    "gap": u @ target[ix] - floor - peak,
                    "max_provider": names[active.argmax()],
                }
            )
        raise Captured(segments, rows)


if __name__ == "__main__":
    folder, lib, out, deg = sys.argv[1:]
    try:
        probe(
            Path(folder),
            lib,
            1,
            int(deg),
            True,
            True,
            equilibrium="static",
            audit=Mass(),
        )
    except Captured as record:
        for k, r in zip(("segment", "cut"), record.args, strict=True):
            save(Path(out), k + "_" + deg, r)
