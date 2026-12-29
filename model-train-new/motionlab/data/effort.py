"""Muscle capacity linearization for offline reference optimization only."""

import numpy as np
from scipy import sparse as sp

from motionlab.body.physics import arms, mj
from motionlab.body.spine import SHARES


def extension_bound(m, d, B, back, velocity, acceleration):
    """Return remaining sagittal extensor authority and local SQP derivatives.

    Both load and capacity are pulled back to the same aggregate coordinate
    by virtual work. The feet are outside this subtree. No fitted contact
    forces, muscle forces or applied moments are written into a simulation.
    """
    d.qvel[:] = B @ velocity
    mj.mj_fwdPosition(m, d)
    mj.mj_fwdVelocity(m, d)
    mj.mj_fwdActuation(m, d)
    col = B[:, 6] * SHARES[0, 0]
    lever = arms(m, d, col)
    capacity = sum(
        -lever[i]
        * mj.mju_muscleGain(
            d.actuator_length[i],
            d.actuator_velocity[i],
            m.actuator_lengthrange[i],
            m.actuator_acc0[i],
            m.actuator_gainprm[i, :9],
        )
        for i in np.flatnonzero(lever > 0)
    )
    inertia = np.empty(m.nv)
    mj.mj_mulM(m, d, inertia, col)
    inertial = inertia @ B
    need = (
        col @ (d.qfrc_bias - d.qfrc_passive - d.qfrc_actuator) + inertial @ acceleration
    )
    # First-order approximation of the main gravitational term. Recompute
    # the actual moment arms and passive forces at each SQP iterate.
    J = np.empty((3, m.nv))
    K = np.empty_like(J)
    mj.mj_jacSubtreeCom(m, d, J, back)
    mj.mj_jacBody(m, d, K, None, back)
    gravity = -m.opt.gravity[2] * m.body_subtreemass[back] * ((J[0] - K[0]) @ B)
    return 0.95 * capacity - need, gravity, inertial


def add_headroom(P, g, A, b, load):
    """Use nonnegative-cost slacks so a failed candidate can be audited and rejected."""
    rows, bound = zip(*load, strict=True)
    C = sp.csc_matrix(np.array(rows)[:, : P.shape[0]])
    n = C.shape[0]
    # With a squared cost the optimal slack is zero whenever the limit is met.
    H = sp.block_diag([P, sp.eye(n) * 4], format="csc")
    G = sp.bmat([[A, None], [C, -sp.eye(n)]], format="csc")
    return H, np.r_[g, np.zeros(n)], G, np.r_[b, bound]
