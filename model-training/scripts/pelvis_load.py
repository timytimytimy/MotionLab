"""Independent COM and base moment effects, no assistance in a live simulation."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture
from joint_source import model
from mechanics import project
from native_report import save
from pelvis_assembly import shifted, sources
from scipy.spatial.transform import Rotation


def guard(full, all_wrist=False):
    spec = fixture(full)
    a = spec.compile()
    w = np.isin(a.wrap_type, [mj.mjtWrap.mjWRAP_CYLINDER, mj.mjtWrap.mjWRAP_SPHERE])
    ids = np.unique(a.wrap_objid[w])
    for i in ids:
        name = a.geom(i).name
        if not name:
            raise ValueError("unlabelled")
        spec.geom(name).mass = 0.0
    if all_wrist:
        from wrist_mass import exclude

        exclude(spec)
    b = spec.compile()
    for k in ("body_mass", "body_inertia", "body_ipos", "body_iquat"):
        keep = [
            i for i in range(a.nbody) if a.body(i).name not in ("lunate_r", "lunate_l")
        ]
        np.testing.assert_array_equal(getattr(a, k)[keep], getattr(b, k)[keep])
    return dict(
        nu=a.nu,
        bodies=a.nbody,
        objects=len(ids),
        before_kg=a.body_mass.sum(),
        after_kg=b.body_mass.sum(),
        all_wrist=int(all_wrist),
        changed=int(sum(a.body_mass != b.body_mass)),
        wrist_kg=b.body("lunate_r").mass[0],
        hand_kg=b.body("lunate_r").subtreemass[0],
    )


def sample(m, angle, load):
    d = mj.MjData(m)
    R = Rotation.from_rotvec([0, np.deg2rad(angle), 0]) * Rotation.from_quat(
        np.roll(d.qpos[3:7], -1)
    )
    d.qpos[3:7] = np.roll(R.as_quat(), 1)
    project(m, d)
    base = d.xpos[1]
    gc = m.opt.gravity
    com = m.body_mass @ d.xipos / m.body_mass.sum()
    np.testing.assert_allclose(com, d.subtree_com[1], atol=1e-12)
    hand = np.mean([d.body("capitate_" + s).xpos for s in "rl"], axis=0)
    net = (com * m.body_mass.sum() + hand * load) / (m.body_mass.sum() + load)
    direct = np.cross(net - base, gc * (m.body_mass.sum() + load))
    jac = np.zeros((3, m.nv))
    mj.mj_jacSubtreeCom(m, d, jac, 1)
    via = jac.T @ (m.body_mass.sum() * gc)
    np.testing.assert_allclose(via, -d.qfrc_bias, atol=1e-9)
    for side in "rl":
        idx = m.body("capitate_" + side).id
        mj.mj_jacBody(m, d, jac, None, idx)
        via += jac.T @ (gc * load / 2)
    np.testing.assert_allclose(direct, R.as_matrix() @ via[3:6], atol=1e-9)
    return net, hand, direct, via[6:]


def loads(folder, old):
    m = model(folder)
    delta, _, _ = sources(folder, old)
    u = shifted(folder, delta)
    for angle in (0, 15, 30, 45, 60):
        for kg in (0, 20, 100):
            x, h, t, j = [
                b - a for a, b in zip(sample(m, angle, kg), sample(u, angle, kg))
            ]
            yield dict(
                root_tilt_deg=angle,
                point_mass_kg=kg,
                com_horizontal_mm=1000 * np.linalg.norm(x[:2]),
                com_vertical_mm=1000 * x[2],
                hand_horizontal_mm=1000 * np.linalg.norm(h[:2]),
                hand_vertical_mm=1000 * h[2],
                base_torque_Nm=np.linalg.norm(t),
                max_internal_SI=max(abs(j)),
            )


if __name__ == "__main__":
    dst = Path(sys.argv[3])
    save(
        dst, "guard", [guard(full, k) for full in (False, True) for k in (False, True)]
    )
    save(dst, "tilt", list(loads(Path(sys.argv[1]), Path(sys.argv[2]))))
