"""Paired reset and passive-drop diagnostics. No reference tracking or policy."""

import hashlib
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from lift_ik import gap, group, inside, solve
from lift_station import VARIANTS, Station, cycle
from native_report import save
from trc_balance import foot_loads
from trc_dynamic import Spine, arms, tangent
from trc_fixture import surface
from trc_loaded_session import shaft
from trc_points import pads
from trc_ranges import violations
from trc_reduced import Knee
from trc_rig import Rig, source_pose
from upper_joint import closest


def identity(m):
    h = hashlib.sha256()
    bar = m.body("equipment").id
    for key in (
        "body_parentid",
        "body_pos",
        "body_quat",
        "body_mass",
        "body_inertia",
        "jnt_axis",
        "jnt_pos",
        "jnt_range",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_contype",
        "geom_conaffinity",
        "eq_data",
        "tendon_adr",
        "wrap_objid",
        "wrap_type",
        "wrap_prm",
        "actuator_trnid",
    ):
        a = getattr(m, key)
        if key.startswith("body_"):
            a = a[:bar]
        h.update(a.tobytes())
    return h.hexdigest()


def reset(r, v, q, *, palms=False):
    m, d = r.m, r.d
    mj.mj_resetData(m, d)
    d.qpos[:7] = q[:7]
    r.ex.forward(d, source_pose(r.ex, r.idx, q))
    r.equipment.select(v, q[-7:])
    r.equipment.place(m, d, q[:-7])
    np.testing.assert_allclose(q, d.qpos, atol=1e-10, rtol=0)
    if list(violations(m, d.qpos)) or np.any(d.qvel) or np.any(d.warning.number):
        raise ValueError("reset")
    contacts = [body for _, body, *_ in pads(r)]
    if palms:
        target = [
            b + "_" + side
            for side in "rl"
            for b in (
                "firstmc",
                "fifthmc",
                "distal_thumb",
                "2distph",
                "3distph",
                "4distph",
                "5distph",
            )
        ]
        if not set(target).issubset(contacts):
            raise ValueError("palm patch coverage")
    elif len(contacts) != 10:
        raise ValueError("digits")
    if any(c.dist < -1e-5 and r.floor not in c.geom for c in d.contact):
        raise ValueError("non-floor collision")


def blade_cloud(m, d, g):
    k = m.geom_dataid[g]
    first = m.mesh_vertadr[k]
    points = m.mesh_vert[first : first + m.mesh_vertnum[k]].astype(float)
    return points @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]


def bench_vertical(r, g):
    # Exact low point over the finite bench top. A zero distance query alone
    # is ambiguous for separated convex meshes in this model.
    m, d = r.m, r.d
    A = d.geom_xmat[g].reshape(3, 3)
    sz = m.geom_size[g]
    p = d.geom_xpos[g]
    if m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH:
        cloud = blade_cloud(m, d, g)
        x = cloud[cloud[:, 2].argmin()]
    elif m.geom_type[g] == mj.mjtGeom.mjGEOM_ELLIPSOID:
        x = p - A @ (sz**2 * A[2]) / np.linalg.norm(sz * A[2])
    elif m.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
        x = p - A[:, 2] * np.sign(A[2, 2]) * sz[1] - [0, 0, sz[0]]
    else:
        raise ValueError("shape")
    bench = r.equipment.bench
    delta = x - d.geom_xpos[bench]
    if np.any(abs(delta[:2]) > m.geom_size[bench, :2]):
        raise ValueError("outside bench")
    return 1000 * (delta[2] - m.geom_size[bench, 2])


def geometry(r, v, span, margin, sig):
    m, d = r.m, r.d
    gear = r.equipment

    def contact(i, *names):
        return 1000 * min(gap(r, j, i) for j in group(m, *names))

    row = {
        "variant": v,
        "layout": sig,
        "span_mm": 1000 * span,
        "stance_mm": 1000 * (d.body("calcn_l").xpos[1] - d.body("calcn_r").xpos[1]),
        "bar_height_mm": 1000 * d.qpos[-5],
        "digits": len(list(pads(r))),
        "arm_margin_deg": margin,
    }
    for s in "rl":
        row[s + "_elbow_deg"] = np.degrees(d.joint("elbow_flex_" + s).qpos[0])
        row[s + "_rear_mm"] = contact(gear.floor, "calcn_" + s)
        row[s + "_front_mm"] = contact(gear.floor, "toes_" + s)
        row[s + "_shin_bar_mm"] = contact(gear.geom, "tibia_" + s)
        points = blade_cloud(m, d, m.geom("scapula_" + s).id) - d.qpos[-7:-4]
        row[s + "_blade_bar_mm"] = 1000 * (
            np.linalg.norm(closest(points[:, [0, 2, 1]])[:2])
            - m.geom_size[gear.geom, 0]
        )
    for b in ("scapula_r", "scapula_l", "head", "pelvis", "thorax"):
        row[b + "_bench_mm"] = (
            min(bench_vertical(r, i) for i in group(m, b)) if v == "bench" else None
        )
    return row


def drop(r, sp, h, kind):
    m, d = r.m, r.d
    m.opt.timestep = h
    k = Knee(r, "trunk")
    for _, bank in r.extra.banks:
        bank.state = os.State(bank.clean_state)
    # Do not read historical squat forces. Re-equilibrate all four groups.
    r.b.routes.apply(m, d)
    r.L = d.actuator_length[r.b.ids].copy()
    r.extraL = d.ten_length[r.extra.ids].copy()
    load = r.force(r.start, lambda act: sp.start(d, act))
    if load.shape != (428,) or not np.isfinite(load).all() or min(load) < 0:
        raise ValueError("forces")
    a = np.zeros(416)
    a[r.keep] = r.start[:358]
    fibers = r.b.equilibrate(r.L, a)[0]
    max_err = 0.0
    for tick in range(1, round(0.010 / h) + 1):
        tangent(r.ex, d)
        mj.mj_step1(m, d)
        r.b.routes.apply(m, d)
        fibers, host, _ = r.b.case.step(d.actuator_length[r.b.ids], fibers, a, h)
        d.qfrc_applied[:] = arms(m, d, np.eye(m.nv))[r.ids].T @ host[r.keep]
        d.qfrc_applied[:] += r.extra.step(m, d, h)
        H = r.thumb.matrix(m, d)
        d.qfrc_applied[:] += H.T @ r.thumb.forces(
            d.ten_length[r.thumb.ids], -H @ d.qvel, r.start[420:]
        )
        tau, force, _err, _power = sp.step(d, h)
        if tick == 1:
            np.testing.assert_allclose(force, load[380:420], rtol=0, atol=1e-6)
        d.qfrc_applied[sp.idx] += tau
        k.step(m, d)
        if np.any(d.warning.number) or not np.isfinite(d.qvel).all():
            raise ValueError("simulation")
        bad = list(violations(m, d.qpos))
        max_err = max(max_err, np.linalg.norm(k.rows[-1][-3:]))
        if bad:
            break
    hist = r.equipment.history
    return dict(
        variant=r.equipment.variant,
        kg=r.equipment.mass,
        mode=kind,
        dt_ms=h * 1000,
        steps=tick,
        ms=tick * h * 1000,
        first_step_ok=int(not bad or tick > 1),
        window_ok=int(not bad),
        axes=" ".join(b[0] for b in bad),
        peak_initial_N=max(load),
        max_human_error_Ns=max_err,
        max_bar_error_Ns=max(x["error_Ns"] for x in hist),
        last_floor_N=foot_loads(m, d).sum(),
        **{
            n: hist[-1][n]
            for n in (
                "block_r",
                "block_l",
                "bench_on_human",
                "human_on_bar",
                "bar_mm",
                "depth_mm",
            )
        },
    )


def main(folder, lib, source, root):
    save(
        root,
        "station",
        [
            cycle(kg, h, w)
            for h in (0.0005, 0.00025)
            for kg, w in [(5, False), (20, False), (20, True)]
        ],
    )
    with np.load(root / "private_20/dev01_1.npz", allow_pickle=False) as z:
        shaft(z, 240, 20)
        seed = z["qpos"][0]
    starts = {}
    rows = []
    views = []
    for kg in (20, 5):
        r = Rig(folder, lib, source, thumb=True, equipment=Station(kg))
        surface(r)
        m, d = r.m, r.d
        r.read(240)
        if kg == 20:
            sig = identity(m)
            mj.mj_saveModel(m, str(root / "station.mjb"), None)
            for v in VARIANTS:
                span = solve(r, seed, v)
                q = d.qpos.copy()
                reset(r, v, q)
                margin = inside(r, v, q)
                starts[v] = {"boundary": q, "interior": d.qpos.copy()}
                reset(r, v, starts[v]["interior"])
                views.append(geometry(r, v, span, margin, sig))
                print(v, margin, flush=True)
            save(root, "geometry", views)
            np.savez_compressed(
                root / "station.npz",
                allow_training=False,
                **{v: starts[v]["interior"] for v in VARIANTS},
            )
        if sig != identity(m):
            raise ValueError("human layout")
        sp = Spine(r)
        for _, bank in r.extra.banks:
            bank.clean_state = os.State(bank.state)
        orig = m.eq_data.copy()
        for v, pair in starts.items():
            for kind, q in pair.items():
                for h in (0.0005, 0.00025):
                    m.eq_data[:] = orig
                    reset(r, v, q)
                    rows.append(drop(r, sp, h, kind))
                    print(v, kg, kind, h, rows[-1]["ms"], rows[-1]["axes"], flush=True)
        save(root, "drops", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
