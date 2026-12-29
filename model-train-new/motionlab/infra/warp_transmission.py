"""Read a unit-gear tendon Jacobian as the actuator moment without re-packing it.

All muscle force laws, per-muscle limits and integration remain upstream.
An immutable sparse address view is separate from the ordinary reset data.
"""

from copy import copy

import numpy as np
import warp as wp
from mujoco_warp._src import forward, passive, smooth
from mujoco_warp._src.types import TrnType


@wp.kernel(enable_backward=False)
def _actuator_state(
    ids: wp.array[wp.vec2i],
    ten_length: wp.array2d[float],
    ten_velocity: wp.array2d[float],
    length: wp.array2d[float],
    velocity: wp.array2d[float],
):
    w, a = wp.tid()
    t = ids[a][0]
    length[w, a] = ten_length[w, t]
    velocity[w, a] = ten_velocity[w, t]


def plan(m, d, changed, *, full_passive=False):
    """Skip only terms proved identically zero for every world in the batch."""
    zero = ("tendon_armature", "body_gravcomp")
    if not full_passive:
        zero += (
            "tendon_stiffness",
            "tendon_stiffnesspoly",
            "tendon_damping",
            "tendon_dampingpoly",
        )
    if (
        set(changed).intersection(
            (*zero, "actuator_gear", "actuator_trntype", "actuator_trnid")
        )
        or m.has_fluid
        or m.flg_adhesion
        or m.nflex
        or m.nhistory
        or m.callback.passive
        or m.callback.act_dyn
        or m.callback.act_gain
        or m.callback.act_bias
        or any(np.any(getattr(m, k).numpy()) for k in zero)
        or np.any(m.actuator_trntype.numpy() != int(TrnType.TENDON))
        or np.any(m.actuator_gear.numpy()[..., 0] != 1.0)
    ):
        return None
    return Transmission(m, d, full_passive=full_passive)


class Transmission:
    def __init__(self, m, d, *, full_passive=False):
        self.full_passive = full_passive
        self.m = m
        self.d = d
        ids = m.actuator_trnid.numpy()[:, 0]
        if (ids < 0).any() or (ids >= m.ntendon).any():
            raise ValueError("Transmission row outside tendon array")

        def repeated(values):
            data = np.broadcast_to(values, (d.nworld, len(values))).copy()
            return wp.array(data, device=d.qvel.device, dtype=wp.int32)

        # Never alias these indices during reset or mw.forward. The original
        # mutable workspace is still used for those calls.
        view = self.view = copy(d)
        view.moment_rownnz = repeated(m.ten_J_rownnz.numpy()[ids])
        view.moment_rowadr = repeated(m.ten_J_rowadr.numpy()[ids])
        view.moment_colind = repeated(m.ten_J_colind.numpy())
        view.actuator_moment = d.ten_J

    def update(self):
        m, d = self.m, self.d
        wp.launch(
            forward._tendon_velocity,
            dim=(d.nworld, m.ntendon),
            inputs=[m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind, d.qvel, d.ten_J],
            outputs=[d.ten_velocity],
        )
        wp.launch(
            _actuator_state,
            dim=(d.nworld, m.nactuator),
            inputs=[m.actuator_trnid, d.ten_length, d.ten_velocity],
            outputs=[d.actuator_length, d.actuator_velocity],
        )

    def velocity(self, *, tree=None):
        m, d = self.m, self.d
        smooth.com_vel(m, d)
        if self.full_passive:
            # Keep the engine's per-world tendon spring and damping terms,
            # including extra passive tendons with no actuator attached.
            passive.passive(m, d)
        else:
            self._without_tendon_springs()
        if tree is None:
            smooth.rne(m, d)
        else:
            tree.rne()

    def _without_tendon_springs(self):
        m, d = self.m, self.d
        wp.launch(
            passive._spring_damper_dof_passive,
            dim=(d.nworld, m.njnt),
            inputs=[
                m.opt.disableflags,
                m.qpos_spring,
                m.jnt_type,
                m.jnt_qposadr,
                m.jnt_dofadr,
                m.jnt_stiffness,
                m.jnt_stiffnesspoly,
                m.dof_damping,
                m.dof_dampingpoly,
                d.qpos,
                d.qvel,
            ],
            outputs=[d.qfrc_spring, d.qfrc_damper],
        )
        wp.launch(
            passive._qfrc_passive_kernel(False, False, True),
            dim=(d.nworld, m.nv),
            inputs=[
                m.jnt_actgravcomp,
                m.dof_jntid,
                d.qfrc_spring,
                d.qfrc_damper,
                d.qfrc_gravcomp,
                d.qfrc_fluid,
                d.qfrc_adhesion,
            ],
            outputs=[d.qfrc_passive],
        )
