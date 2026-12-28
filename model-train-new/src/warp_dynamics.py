"""Training-only schedule for MuJoCo Warp 3.16 spatial tendons.

Run upstream dynamics kernels, including site/geom wrapping and Jacobians.
Do not export ragged wrap points for rendering or post-constraint RNE.
This is an explicit opt-in for closed-loop rollouts without those consumers.
"""

import mujoco_warp as mw
import numpy as np
import warp as wp

from physics import mj


def check_supported(native, model):
    if (
        mw.__version__ != "3.16.0"
        or native.opt.integrator != mj.mjtIntegrator.mjINT_EULER
        or native.opt.enableflags
        or native.opt.disableflags
        or native.nflex
        or np.any(native.sensor_type != mj.mjtSensor.mjSENS_TOUCH)
        or model.callback.control is not None
        or model.opt.run_rne_postconstraint
        or model.sensor_rne_postconstraint
        or not model.opt.run_collision_detection
        or model.wrap_jnt_adr.size
        or not model.wrap_site_pair_adr.size
        or not model.wrap_geom_adr.size
    ):
        raise ValueError("This model needs the standard Warp step")


def path_geometry(m, d, points):
    """Evaluate all spatial terms using the pinned upstream kernels.

    points contains the actual tangent points computed by the geometry
    kernel. Its force and moment outputs do not depend on flattening these
    points into d.wrap_xpos. That final export is the only tendon pass omitted.
    """
    from mujoco_warp._src import smooth

    d.ten_length.zero_()
    d.ten_J.zero_()
    ancestry = [m.body_parentid, m.body_rootid, m.body_dofnum, m.body_dofadr]
    rows = [m.site_bodyid, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind]
    sites = [d.site_xpos, d.subtree_com, d.cdof]
    outputs = [d.ten_J, d.ten_length]
    wp.launch(
        smooth._spatial_site_tendon,
        dim=(d.nworld, m.wrap_site_pair_adr.size),
        inputs=[
            *ancestry,
            *rows,
            m.wrap_objid,
            m.tendon_site_pair_adr,
            m.wrap_site_pair_adr,
            m.wrap_pulley_scale,
            *sites,
        ],
        outputs=outputs,
    )
    wp.launch(
        smooth._spatial_geom_tendon,
        dim=(d.nworld, m.wrap_geom_adr.size),
        inputs=[
            *ancestry,
            m.geom_bodyid,
            m.geom_size,
            *rows,
            m.wrap_type,
            m.wrap_objid,
            m.wrap_prm,
            m.tendon_geom_adr,
            m.wrap_geom_adr,
            m.wrap_pulley_scale,
            d.geom_xpos,
            d.geom_xmat,
            *sites,
        ],
        outputs=[*outputs, points],
    )


def step(m, d, points):
    """Mirror the Euler execution order, using the same solver and factorization."""
    from mujoco_warp._src import smooth

    mw.kinematics(m, d)
    mw.com_pos(m, d)
    path_geometry(m, d, points)
    mw.crb(m, d)
    smooth.tendon_armature(m, d)
    mw.collision(m, d)
    mw.make_constraint(m, d)
    mw.transmission(m, d)
    d.sensordata.zero_()
    mw.sensor_pos(m, d)
    mw.fwd_velocity(m, d)
    mw.sensor_vel(m, d)
    mw.fwd_actuation(m, d)
    mw.fwd_acceleration(m, d, factorize=True)
    mw.solve(m, d)
    mw.sensor_acc(m, d, skip_rne_postconstraint=True)
    mw.euler(m, d)
