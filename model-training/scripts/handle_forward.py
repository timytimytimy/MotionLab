"""Forward release of the right wrist and digits, with the cylinder stationary."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from bone_rod import Rod
from handle_inertia import meter, models, mounted, place, save


def run(ms):
    m, start = mounted(29)
    place(m, start)
    m.opt.timestep = 0.001 * ms
    variants = models(m)
    for mode, v in variants.items():
        d = mj.MjData(v)
        for key in ("qpos", "qvel", "mocap_pos", "mocap_quat", "act", "ctrl"):
            getattr(d, key)[:] = getattr(start, key)
        rod = Rod(v)
        mj.mj_forward(v, d)
        if any(c.dist < 0 and rod.rod in c.geom for c in d.contact):
            raise ValueError("initial overlap")
        data = []
        for i in range(round(300 / ms)):
            mj.mj_step(v, d)
            if d.warning.number.any() or abs(d.time - (i + 1) * ms * 0.001) > 1e-10:
                raise RuntimeError((mode, i))
            a = meter(v, d, rod.rod)
            _, vertices, planes = zip(*rod.distances(d), strict=True)
            data.append(
                [a[3], a[4], min(vertices) * 1000, min(planes) * 1000, a[2], a[5]]
            )
        r = np.array(data)
        for begin, end in ((0, 100), (100, 200), (200, 300)):
            w = r[round(begin / ms) : round(end / ms)]
            yield {
                "ms": ms,
                "mode": mode,
                "start": begin,
                "end": end,
                "normal_mean_N": np.mean(w[:, 0]),
                "peak_mm": np.max(w[:, 1]),
                "min_vertex_mm": min(w[:, 2]),
                "min_plane_mm": min(w[:, 3]),
                "push_z_N": w[:, 4].mean(),
                "no_contact_ms": ms * (w[:, 5] == 0).sum(),
            }


if __name__ == "__main__":
    save(Path(sys.argv[1]), "dynamic_" + sys.argv[2], list(run(float(sys.argv[2]))))
