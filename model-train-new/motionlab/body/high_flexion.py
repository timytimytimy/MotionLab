"""Opt-in high-flexion MyoFullBody, shared by offline references and simulation.

Assemble from the verified donor. The standard benchmark body stays unchanged.
"""

from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

from motionlab.body import HIGH_FLEXION_DONOR as DONOR
from motionlab.body.physics import body_spec, compile_body, mj, project
from motionlab.body.subjects import Shape, neutral, stock_lengths
from motionlab.body.anatomy import provenance

ONSET = 135.5
REFERENCE = 146.1
LEVER = 0.139


def source(path):
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        result = dict(data)
    digest = json.loads((path.parent / "digest.json").read_text())
    if (
        digest["source"] != DONOR
        or str(result["donor"]) != DONOR
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest["sha"]
    ):
        raise ValueError("Invalid donor or measurement archive")
    return result


def arc(points, steps):
    """Continue the last 20° as a local osculating circle; measured part is unchanged."""
    p = points[-41:]
    r = np.linalg.lstsq(
        2 * (p - p[-1]), np.sum(p * p, axis=1) - p[-1] @ p[-1], rcond=None
    )[0]
    a, b = p[-2] - r, p[-1] - r
    arc = np.arctan2(np.linalg.det(np.stack([a, b])), a @ b) * np.arange(1, steps + 1)
    return r + np.outer(np.cos(arc), b) + np.outer(np.sin(arc), [-b[1], b[0]])


def fit(master, values):
    """Fourth order equals the native joint coupling order. Include extrema."""
    coeff = np.polynomial.polynomial.polyfit(master, values, 4)
    extrema = np.polynomial.polynomial.polyroots(
        np.polynomial.polynomial.polyder(coeff)
    )
    domain = np.r_[
        master[[0, -1]],
        extrema.real[
            (abs(extrema.imag) < 1.0e-8)
            & (extrema.real >= master[0])
            & (extrema.real <= master[-1])
        ],
    ]
    bounds = np.r_[np.polynomial.polynomial.polyval(domain, coeff), values]
    return coeff, np.array([bounds.min(), bounds.max()])


def charts(spec, data, side):
    q = data["angle"]
    if len(q) != 281 or not np.allclose(q, np.radians(np.arange(281) / 2)):
        raise ValueError("Expected a half-degree 2023 knee grid")
    master = "knee_angle_" + side
    spec.joint(master).range = q[[0, -1]]
    p = data["tibia_xyz_" + side]
    centre = p.mean(0)
    _, _, frame = np.linalg.svd(p - centre, full_matrices=False)
    tibia = spec.body("tibia_" + side)
    tibia.pos = centre
    links = {}
    for i, name in enumerate(["translation1", "translation2"]):
        spec.joint("knee_angle_" + name + "_" + side).axis = frame[i]
        links[name] = (p - centre) @ frame[i]
    for name in ("rotation2", "rotation3"):
        links[name] = data[name + "_" + side]
    active = q <= data["knots_" + side]
    n = int(active.sum())
    if n != 241:
        raise ValueError("Patellar source knots differ")
    patella = data["patella_xyz_" + side][active] - spec.body("patella_" + side).pos
    xy = patella[:, :2]
    xy = np.vstack([xy, arc(xy, len(q) - n)])
    links["beta_translation1"], links["beta_translation2"] = xy.T
    rotation = Rotation.from_matrix(data["patella_rot_" + side][active]).as_rotvec()[
        :, 2
    ]
    t = (q[n:] - q[n - 1]) / (q[-1] - q[n - 1])
    slope = (rotation[-1] - rotation[-2]) / (q[n - 1] - q[n - 2])
    # Estimated extension beyond the spline, following the published average
    # relative patellar rotation (2/3 of knee flexion), not individual data.
    rot = rotation[-1] + (q[-1] - q[n - 1]) * (
        slope * t * (1 - t) ** 2 - (2 / 3) * t * t * (2 - t)
    )
    links["beta_rotation1"] = np.r_[rotation, rot]
    for name, values in links.items():
        key = "knee_angle_" + name + "_" + side
        (eq,) = [x for x in spec.equalities if x.name1 == key and x.name2 == master]
        coeff, bounds = fit(q, values)
        eq.data[:5] = coeff
        spec.joint(key).range = bounds


def paths(spec, data):
    for name, p in data.items():
        if name.startswith("site_"):
            key = name[5:]
            target = spec.site(key)
            if target is None:
                raise ValueError("Missing knee muscle point " + key)
            target.pos = p
        if name.startswith("cylinder_"):
            key = name[9:]
            if key.startswith(("GasLat_at_condyles_", "GasMed_at_condyles_")):
                # The host uses only one cylinder on this biarticular muscle.
                # Its second donor wrap is not represented by this retargeting.
                continue
            if key.startswith("KnExtVL_at_fem_"):
                side = key[-1]
                first = spec.geom("KnExt_at_fem_" + side + "_wrap")
                spec.body("femur_" + side).add_geom(
                    name=key + "_wrap",
                    type=first.type,
                    contype=0,
                    conaffinity=0,
                    quat=first.quat,
                    pos=p[:3],
                    size=first.size,
                    rgba=[0.0, 0.0, 0.0, 0.0],
                    group=first.group,
                    density=0.0,
                )
                spec.site(
                    "KnExt_at_fem_" + side + "_site_vaslat_" + side + "_side"
                ).pos[:] += p[:3] - first.pos
                continue
            geom = spec.geom(key + "_wrap")
            if geom is None or geom.type != mj.mjtGeom.mjGEOM_CYLINDER:
                raise ValueError("Missing knee cylinder " + name)
            delta = p[:3] - geom.pos
            geom.pos = p[:3]
            geom.size[0] = p[3]
            # Preserve side-site direction relative to the relocated cylinder.
            if np.linalg.norm(delta) > 1.0e-6:
                for tendon in spec.tendons:
                    for w in tendon.path:
                        if (
                            w.type
                            in (mj.mjtWrap.mjWRAP_SPHERE, mj.mjtWrap.mjWRAP_CYLINDER)
                            and w.target.name == geom.name
                            and w.sidesite
                        ):
                            w.sidesite.pos[:] += delta


def spring(mass):
    """Least-squares quadratic in compression, through both calibration endpoints.

    Native MuJoCo uses signed extension d for a force -k1*d-k2*d². Coefficients
    below keep the force non-negative and potential monotonically increasing
    for all compressions. Beyond the dead band there is no tensile force in the
    reachable interval. The calibration reference is not a simulated knee pose.
    """
    x = np.linspace(0.0, 1.0, 257)
    alpha = (x - x * x) @ (x**1.5 - x * x) / ((x - x * x) @ (x - x * x))
    length = (
        2 * LEVER * (np.cos(np.deg2rad(ONSET / 2)) - np.cos(np.deg2rad(REFERENCE / 2)))
    )
    return np.array([mass * alpha / length, -mass * (1 - alpha) / length**2, 0.0])


def contact(spec, m):
    for side in "rl":
        tibia = "tibia_" + side
        femur = "femur_" + side
        d = mj.MjData(m)
        project(m, d)
        a = d.body(femur)
        b = d.body(tibia)
        p = a.xmat.reshape(3, 3).T @ (b.xpos - a.xpos) + [0.0, LEVER, 0.0]
        q = np.array([0.0, -LEVER, 0.0])
        d.joint("knee_angle_" + side).qpos[0] = np.deg2rad(ONSET)
        project(m, d)
        length = np.linalg.norm(
            a.xpos + a.xmat.reshape(3, 3) @ p - b.xpos - b.xmat.reshape(3, 3) @ q
        )
        name = "thigh_calf_" + side
        tendon = spec.add_tendon(name=name)
        for body, point in [(femur, p), (tibia, q)]:
            label = "tissue_" + body
            spec.body(body).add_site(
                name=label, pos=point, size=[0.002, 0.0, 0.0], rgba=[0.0, 0.0, 0.0, 0.0]
            )
            tendon.wrap_site(label)
        tendon.springlength = [length, 2.0]
        tendon.stiffness = spring(m.body_mass.sum())


def tracking_body(data, shape=Shape()):
    """Single anatomy factory for the neutral-spine teacher and its tracking task."""
    return assemble(data, shape, source_spine=True)


def assemble(data, shape=Shape(), *, source_spine=False):
    spec = body_spec()
    if source_spine:
        from motionlab.body.spine import restore

        restore(spec)
    for side in "rl":
        charts(spec, data, side)
    paths(spec, data)
    if shape != Shape():
        from motionlab.body.subjects import resize

        resize(spec, shape)
    bare = compile_body(spec)
    contact(spec, bare)
    m = compile_body(spec)
    for side in "rl":
        target = m.tendon("vaslat_" + side + "_tendon").id
        start = m.tendon_adr[target]
        (index,) = [
            i
            for i in range(start, start + m.tendon_num[target])
            if m.wrap_type[i] == mj.mjtWrap.mjWRAP_CYLINDER
        ]
        m.wrap_objid[index] = m.geom("KnExtVL_at_fem_" + side + "_wrap").id
    ratio = neutral(m) / stock_lengths()
    if not (np.isfinite(ratio) & (ratio > 0.0)).all():
        raise ValueError("Invalid resting muscle length")
    m.actuator_lengthrange *= ratio[:, None]
    mj.mj_setConst(m, mj.MjData(m))
    return m


DETAIL_FIELDS = (
    "jnt_axis",
    "jnt_pos",
    "body_quat",
    "geom_quat",
    "geom_contype",
    "geom_conaffinity",
    "wrap_objid",
    "wrap_type",
    "tendon_adr",
    "tendon_num",
    "tendon_stiffness",
    "tendon_stiffnesspoly",
    "tendon_lengthspring",
    "actuator_trnid",
)


def fingerprint(m):
    """Bind the wrapping geometry, transmission and contact energy as well as mass."""

    h = hashlib.sha256(provenance(m).encode())
    for key in DETAIL_FIELDS:
        h.update(getattr(m, key).tobytes())
    h.update(
        np.array(
            [m.opt.timestep, m.opt.iterations, m.opt.ls_iterations, *m.opt.gravity],
            dtype="<f8",
        ).tobytes()
    )
    return h.hexdigest()


def shortening(body):
    m = body.m
    d = body.d
    z = []
    for side in "rl":
        name = "thigh_calf_" + side
        stop = m.tendon_lengthspring[m.tendon(name).id, 0]

        def site(key):
            i = m.site(key).id
            b = m.site_bodyid[i]
            return d.xpos[b] + d.xmat[b].reshape(3, 3) @ m.site_pos[i]

        gap = site("tissue_femur_" + side) - site("tissue_tibia_" + side)
        z.append(1000 * (stop - np.linalg.norm(gap)))
    return np.asarray(z)
