"""The shoulder decomposition frames carry coordinates, not physical segments."""

import mujoco as mj
import numpy as np

FRAMES = tuple(
    f"{n}_{s}"
    for s in "rl"
    for n in ("clavphant", "scapphant", "humphant", "humphant1")
)


def physical_frames(m):
    ids = [m.body(n).id for n in FRAMES]
    if {i for i in range(m.nbody) if "phant" in m.body(i).name} != set(ids):
        raise ValueError("unknown intermediate frame")
    np.testing.assert_array_equal(m.body_inertia[ids], np.ones((8, 3)))
    np.testing.assert_allclose(m.body_mass[ids], 0.001, rtol=0, atol=1e-12)
    if np.any(m.body_geomnum[ids]) or np.any(
        np.isin(m.geom_bodyid[m.geom_contype != 0], ids)
    ):
        raise ValueError("frame carries geometry")
    # Keep joint axes, armature, damping, tendons, collision and constraints intact.
    # Recompute the derived constants before allocating the live integration state.
    m.body_mass[ids] = 0
    m.body_inertia[ids] = 0
    mj.mj_setConst(m, mj.MjData(m))
    if not np.isfinite(m.dof_invweight0).all() or (m.dof_M0 <= 0).any():
        raise ValueError("singular inertia")
    return ids
