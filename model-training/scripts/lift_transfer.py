"""Replay recovered muscle activation, not target reactions, on the free station."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from lift_capacity import matrices, prepare, recruit, static
from lift_ik import inside, solve
from lift_probe import geometry, identity, reset
from lift_receipt import clearance, partition, summarize
from lift_station import VARIANTS, Station
from native_report import save
from trc_arm_audit import axes
from trc_balance import foot_loads
from trc_dynamic import Spine, arms, tangent
from trc_fixture import surface
from trc_ranges import violations
from trc_reduced import Knee
from trc_rig import Rig
from trc_static_bar import balance


def trial(r, sp, v, q, h, act, real, duration=0.05, *, palms=False):
    m, d = r.m, r.d
    m.opt.timestep = h
    reset(r, v, q, palms=palms)
    k = Knee(r, "trunk")
    for _, bank in r.extra.banks:
        bank.state = os.State(bank.clean_state)
    r.b.routes.apply(m, d)
    r.L = d.actuator_length[r.b.ids].copy()
    r.extraL = d.ten_length[r.extra.ids].copy()
    load = r.force(act, lambda u: sp.start(d, u))
    np.testing.assert_allclose(load, real, rtol=0, atol=1e-6)
    a = np.zeros(416)
    a[r.keep] = act[:358]
    fibers = r.b.equilibrate(r.L, a)[0]
    gear = r.equipment
    rows = []
    for tick in range(1, round(duration / h) + 1):
        tangent(r.ex, d)
        mj.mj_step1(m, d)
        r.b.routes.apply(m, d)
        fibers, host, _ = r.b.case.step(d.actuator_length[r.b.ids], fibers, a, h)
        d.qfrc_applied[:] = arms(m, d, np.eye(m.nv))[r.ids].T @ host[r.keep]
        d.qfrc_applied[:] += r.extra.step(m, d, h)
        H = r.thumb.matrix(m, d)
        d.qfrc_applied[:] += H.T @ r.thumb.forces(
            d.ten_length[r.thumb.ids], -H @ d.qvel, act[420:]
        )
        tau, force, _, _ = sp.step(d, h)
        if tick == 1:
            np.testing.assert_allclose(force, load[380:420], rtol=0, atol=1e-6)
        d.qfrc_applied[sp.idx] += tau
        dead = v in ("conventional", "sumo")
        before = clearance(m, d, gear) if dead else None
        k.step(m, d)
        after = clearance(m, d, gear) if dead else None
        if np.any(d.warning.number) or not np.isfinite(d.qvel).all():
            raise ValueError("simulation")
        bad = list(violations(m, d.qpos))
        rows.append(
            dict(
                variant=v,
                kg=gear.mass,
                dt_ms=1000 * h,
                ms=tick * h * 1000,
                floor_N=foot_loads(m, d).sum(),
                body_err_Ns=np.linalg.norm(k.rows[-1][-3:]),
                axes=" ".join(x[0] for x in bad),
                start_gap_mm=before,
                end_gap_mm=after,
                **partition(m, d, gear),
                **gear.history[-1],
            )
        )
        if bad:
            break
    return rows


def screen(r, v, kg):
    J, G = matrices(r, v, True)
    # Relaxing axes must retain real support columns, especially shoulder-on-bench.
    J = np.c_[J, np.vstack([G, np.zeros((6, G.shape[1]))])]
    _, ix = axes(r)
    load = np.r_[-kg * r.m.opt.gravity, np.zeros(3)]
    row = {"variant": v, "kg": kg}
    for label, sel in (
        ("girdle", np.r_[0:5, 12:17]),
        ("digits", np.r_[24:64]),
        ("arms", np.r_[0:24]),
        ("upper", np.arange(64)),
    ):
        idx = ix[sel]
        out = balance(r.M[idx], r.target[idx], J[np.r_[idx, 90:96]], load)
        if out is None:
            raise ValueError("bar balance")
        row[label + "_outer_Nm"] = out[0]
    for label, outer, margin in (
        ("strict_inner", False, False),
        ("strict_outer", True, False),
        ("margin_outer", True, True),
    ):
        row[label + "_Nm"] = static(r, v, kg, outer, margin)[0]
    return row


def main(folder, lib, source, root, out):
    with np.load(root / "station.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        poses = {v: z[v] for v in VARIANTS}
    rows = []
    summary = []
    traces = []
    plans = []
    anatomy = []
    with np.load(root / "private_20/dev01_1.npz", allow_pickle=False) as z:
        from trc_loaded_session import shaft

        shaft(z, 240, 20)
        seed = z["qpos"][0]
    for kg in (20, 5):
        r = Rig(folder, lib, source, thumb=True, equipment=Station(kg))
        surface(r)
        m, d = r.m, r.d
        r.read(240)
        sp = Spine(r)
        for _, bank in r.extra.banks:
            bank.clean_state = os.State(bank.state)
        if kg == 20:
            sig = identity(m)
            span = solve(r, seed, "bench", head=True, offset=0.2)
            margin = inside(r, "bench", d.qpos.copy())
            poses["bench_head"] = d.qpos.copy()
            margin2 = inside(r, "bench", d.qpos.copy(), bench_blades=True)
            poses["bench_blades"] = d.qpos.copy()
            for tag, amount in (
                ("bench", None),
                ("bench_head", margin),
                ("bench_blades", margin2),
            ):
                reset(r, "bench", poses[tag])
                item = geometry(r, "bench", span, amount, sig)
                item["variant"] = tag
                import fcl
                from rib_blade import mesh

                ribs, _ = mesh(m, d, "torso_geom_13")
                for side in "rl":
                    blade, _ = mesh(m, d, "scapula_" + side)
                    dist = fcl.distance(
                        ribs, blade, fcl.DistanceRequest(), fcl.DistanceResult()
                    )
                    if not np.isfinite(dist) or dist <= 0:
                        raise ValueError("rib crossing")
                    item["rib_" + side + "_mm"] = 1000 * dist
                anatomy.append(item)
            save(out, "bench", anatomy)
            np.savez_compressed(
                out / "bench.npz",
                allow_training=False,
                **{v: q for v, q in poses.items() if v.startswith("bench")},
            )
        if sig != identity(m):
            raise ValueError("layout")
        eq = m.eq_data.copy()
        for tag, q in poses.items():
            v = "bench" if tag.startswith("bench") else tag
            m.eq_data[:] = eq
            fn = prepare(r, sp, v, q)
            if kg == 20:
                for weight in (0, 5, 20):
                    rec = screen(r, v, weight)
                    rec["variant"] = tag
                    rows.append(rec)
                save(out, "capacity", rows)
            demands = [kg]
            if v in ("conventional", "sumo"):
                demands.append(20 if kg == 5 else 40)
            for plan in demands:
                m.eq_data[:] = eq
                fn = prepare(r, sp, v, q)
                act, force, res, err = recruit(r, fn, v, plan)
                plans.append(
                    {
                        "variant": tag,
                        "kg": kg,
                        "plan_kg": plan,
                        "max_joint_error_Nm": res,
                        "max_force_error_N": err,
                        "peak_activation": max(act),
                    }
                )
                save(out, "recruit", plans)
                for h in (0.0005, 0.00025):
                    m.eq_data[:] = eq
                    data = trial(r, sp, v, q, h, act, force)
                    for row in data:
                        row["variant"] = tag
                        row["plan_kg"] = plan
                    rec = summarize(data, plan)
                    print(
                        tag,
                        kg,
                        plan,
                        h,
                        rec["valid_ms"],
                        rec["axes"],
                        rec["peak_gap_mm"],
                        rec["simultaneous_ms"],
                        flush=True,
                    )
                    summary.append(rec)
                    traces.extend(data)
                save(out, "summary", summary)
                save(out, "transfer", traces)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
