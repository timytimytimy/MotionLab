"""Training-only schedule for MuJoCo Warp 3.16 spatial tendons.

Run upstream dynamics kernels, including site/geom wrapping and Jacobians.
Do not export ragged wrap points for rendering or post-constraint RNE.
This is an explicit opt-in for closed-loop rollouts without those consumers.
"""

import mujoco_warp as mw
import numpy as np
import warp as wp

from motionlab.body.physics import mj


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


def step(
    m,
    d,
    points,
    *,
    factor=None,
    paths=None,
    transmission=None,
    mark=None,
    tree=None,
    side=None,
):
    """Mirror the Euler execution order, using the same solver and factorization."""
    from mujoco_warp._src import smooth

    if mark is not None:
        mark("kinematics")
    mw.kinematics(m, d)
    if side is not None:
        # Geometry is complete. Broad/narrow phase only read these transforms.
        with wp.ScopedStream(side, sync_enter=True, sync_exit=False):
            mw.collision(m, d)
    if mark is not None:
        mark("com_pos")
    if tree is None:
        mw.com_pos(m, d)
    else:
        tree.com()
    if mark is not None:
        mark("tendon")
    if paths is None:
        path_geometry(m, d, points)
    else:
        paths.evaluate()
    if mark is not None:
        mark("inertia")
    if tree is None:
        mw.crb(m, d)
    else:
        tree.crb()
    if transmission is None:
        smooth.tendon_armature(m, d)
    if mark is not None:
        mark("collision")
    if side is None:
        mw.collision(m, d)
        if mark is not None:
            mark("constraints")
        mw.make_constraint(m, d)
    else:
        # The stream now has both contacts and the current tendon Jacobian.
        with wp.ScopedStream(side, sync_enter=True, sync_exit=False):
            mw.make_constraint(m, d)
    if mark is not None:
        mark("transmission")
    if transmission is None:
        mw.transmission(m, d)
    else:
        transmission.update()
    d.sensordata.zero_()
    mw.sensor_pos(m, d)
    if mark is not None:
        mark("velocity")
    if transmission is None:
        mw.fwd_velocity(m, d)
    else:
        transmission.velocity(tree=tree)
    mw.sensor_vel(m, d)
    if mark is not None:
        mark("muscles")
    mw.fwd_actuation(m, d if transmission is None else transmission.view)
    if mark is not None:
        mark("acceleration")
    if factor is None:
        mw.fwd_acceleration(m, d, factorize=True)
    else:
        factor.acceleration()
    if side is not None:
        wp.wait_stream(side)
    if mark is not None:
        mark("solver")
    mw.solve(m, d)
    if mark is not None:
        mark("sensor")
    mw.sensor_acc(m, d, skip_rne_postconstraint=True)
    if mark is not None:
        mark("integration")
    if factor is None:
        mw.euler(m, d)
    else:
        factor.euler()
