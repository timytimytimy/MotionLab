"""Native inverse dynamics at matched contact depth and zero speed/acceleration."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import change
from floor_grip import initial, model
from native_report import save


def sample(m, side, tag, segment):
    d = initial(m, side, 0)
    rod = m.geom("rod").id
    (pad,) = np.flatnonzero(
        (m.geom_bodyid == m.body(segment[-1] + "midph_" + side).id)
        & (m.geom_contype != 0)
    )
    u = d.geom_xmat[rod].reshape(3, 3)[:, 2]
    v = d.geom_xmat[pad].reshape(3, 3)[:, 2]
    n = np.cross(u, v)
    n /= np.linalg.norm(n)
    x = d.geom_xpos[pad].copy()
    if n @ (d.geom_xpos[rod] - x) < 0:
        n = -n
    radius = m.geom_size[pad, 0]
    for depth in (0, 0.5, 1, 2, 4, 1000 * radius):
        d.qpos[-7:-4] = x + n * (radius + m.geom_size[rod, 0] - depth * 0.001)
        d.qvel[:] = 0
        d.qacc[:] = 0
        mj.mj_inverse(m, d)
        hits = [(i, c) for i, c in enumerate(d.contact) if set(c.geom) == {rod, pad}]
        if len(hits) != 1:
            raise ValueError((segment, depth, len(hits)))
        i, c = hits[0]
        j = c.efc_address
        if j < 0:
            raise ValueError("inactive")
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        k, _, imp, _ = d.efc_KBIP[j]
        R = d.efc_R[j]
        expected = k * imp * (d.efc_margin[j] - d.efc_pos[j]) / R
        np.testing.assert_allclose(f[0], expected, atol=1e-8, rtol=0)
        np.testing.assert_allclose(-1000 * c.dist, depth, atol=0.001, rtol=0)
        yield dict(
            side=side,
            mode=tag,
            segment=segment,
            depth_mm=depth,
            radius_mm=1000 * radius,
            margin_mm=c.includemargin * 1000,
            R=R,
            KD=k * imp,
            normal_N=f[0],
            error_N=abs(expected - f[0]),
        )


def audit(side):
    for geo, rot, tag in [
        (False, True, "host"),
        (False, False, "no_rotor"),
        (True, True, "shape"),
        (True, False, "both"),
    ]:
        m = model(side, 5, wrist=True)
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
        change(m, geo, rot)
        for segment in ["midph" + str(k) for k in range(2, 6)]:
            yield from sample(m, side, tag, segment)


if __name__ == "__main__":
    for side in "rl":
        save(Path(sys.argv[1]), "indent_" + side, list(audit(side)))
