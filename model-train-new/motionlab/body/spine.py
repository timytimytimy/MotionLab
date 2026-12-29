"""OpenSim trunk chart for the 354-channel tracking body, in local hinge units.

Only the calibration numbers are required at runtime. The optional integration
test checks the five resulting transforms against the pinned OpenSim model.
"""

import numpy as np

SOURCE = "b658abacb71b114704e16ad63288ee78c21eca3db8fcbdf863606e3529ae00c9"
MASTER = ("flex_extension", "lat_bending", "axial_rotation")
# Columns in source coordinate order. Rows from L5/S1 to L1/L2.
SHARES = np.array(
    [
        [0.125, 0.1356, 0.207792207792208],
        [0.185, 0.181086173, 0.220779220779221],
        [0.204, 0.245331965, 0.220779220779221],
        [0.231, 0.250128491, 0.181818181818182],
        [0.255, 0.188, 0.168831168831169],
    ]
)
BOUNDS = np.array(
    [
        [-1.22173048, 0.45378561],
        [-0.43633231, 0.43633231],
        [-0.785398163, 0.785398163],
    ]
)
PIVOTS = (
    ((-0.098, 0.071, 0), (0, 0, 0)),
    ((0.010, 0.0296, 0), (0.001, -0.0025, 0)),
    ((0, 0.032, 0), (-0.0006, -0.0012, 0)),
    ((-0.008, 0.0312, 0), (-0.0013, -0.0039, 0)),
    ((-0.010, 0.025, 0), (0.0014, -0.0038, 0)),
)


def restore(spec):
    """Map source coordinates to the native L5 angles before body scaling."""
    constraints = {(eq.name1, eq.name2): eq for eq in spec.equalities}
    for i, (parent, child) in enumerate(PIVOTS):
        level = 5 - i
        body = spec.body(f"lumbar{level}")
        if not np.allclose(body.pos, np.subtract(parent, child), rtol=0, atol=1e-8):
            raise ValueError("Unexpected lumbar frame")
        for j, suffix in enumerate(("FE", "LB", "AR")):
            master = MASTER[j]
            name = f"L{level}_L{level+1}_{suffix}" if i else master
            joint = spec.joint(name)
            if joint.parent.name != body.name or not np.allclose(joint.pos, 0):
                raise ValueError("Unexpected joint chart for " + name)
            joint.pos = child
            joint.range = BOUNDS[j] * SHARES[i, j]
            if i:
                constraints[name, master].data[:5] = [
                    0,
                    SHARES[i, j] / SHARES[0, j],
                    0,
                    0,
                    0,
                ]

    # The host's abdominal frame is parented to L5. Keep its own local pivot
    # and inheritance of lateral/axial rotation. Preserve the sagittal fraction
    # of total trunk flexion, accounting for what L5 already contributes.
    abdomen = spec.body("Abdomen")
    link = constraints["Abs_r3", MASTER[0]]
    if abdomen.parent.name != "lumbar5" or not np.isclose(link.data[1], 0.6429):
        raise ValueError("Unexpected abdominal chart")
    link.data[1] = link.data[1] / SHARES[0, 0] - 1


def relative(d):
    """Actual sacrum-to-upper-lumbar orientation, excluding global pelvis tilt."""
    return d.body("sacrum").xmat.reshape(3, 3).T @ d.body("lumbar1").xmat.reshape(3, 3)
