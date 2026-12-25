"""Framewise bounded retarget. A geometric test only. Keep all private inputs local."""

import os, sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from kit_routes import inputs, Pair, save
from free_blade import KEYS, host, mj, Rotation


def audit(
    folder,
    files,
    side,
    *,
    recover=False,
    continuous=False,
    predict=False,
    dual=False,
    barrier=False,
):
    p = Pair(folder, True)
    base = Pair(folder, False)
    m, d = p.m, p.d
    keys = [k[:-1] + side for k in KEYS] + [k + "_" + side for k in base.keys[3:5]]
    arm = "capitate_" + side
    bounds = np.array([p.bounds[p.keys.index(k[:-2])] for k in keys])
    lo, hi = bounds.T
    idx = [m.joint(k).qposadr[0] for k in keys]
    mask = np.isin(m.eq_obj2id, [m.joint(k).id for k in keys])
    masters = m.jnt_qposadr[m.eq_obj2id[mask]]
    dep = m.jnt_qposadr[m.eq_obj1id[mask]]
    coef = m.eq_data[mask, :5]
    if barrier:
        dual = True
    if dual:
        predict = True
        raw_hits = 0
        axis = "none"
        bone = np.zeros(3)
        peak_offset = 0
    if predict:
        import fcl
        from rib_blade import mesh

        p.ex.forward(d, {})
        initial_x, initial_R = host(d, "scapula_" + side)
        rib, _ = mesh(m, d, "torso_geom_13")
        blade, _ = mesh(m, d, "scapula_" + side)
        gid = m.geom("scapula_" + side).id
        R0 = d.geom_xmat[gid].reshape(3, 3).copy()
        x0 = d.geom_xpos[gid].copy()
        collisions = 0
        seed_peak = 0
        continuous = True
    if continuous:
        recover = True
    wrist_max = 0.0
    fallback = 0
    ok = bad = skip = changed = 0
    worst = np.zeros(4)
    peak = 0
    p.muscles = [p.o.getMuscles().get("BIClong")]
    traces = []
    for model, Q in inputs(files):
        path = Q[:, [model.joint(k + "_" + side).qposadr[0] for k in base.keys]]
        prev = None
        for q in path:
            fixed = {
                k + "_" + side: v for k, v in zip(base.keys[5:], q[5:], strict=True)
            }
            outside = any(
                not a <= v <= b
                for v, (a, b) in zip(q[5:], base.bounds[5:], strict=True)
            )
            if outside and not recover:
                skip += 1
                prev = None
                continue
            base.ex.forward(
                base.d, {k + "_" + side: v for k, v in zip(base.keys, q, strict=True)}
            )
            x, R = host(base.d, arm)
            seed = np.array([base.d.joint(k).qpos[0] for k in keys])
            p.ex.forward(d, dict(zip(keys, seed)) | fixed)

            def delta():
                y, S = host(d, arm)
                return np.r_[y - x, Rotation.from_matrix(R.T @ S).as_rotvec()]

            if max(abs(delta())) > 1e-8:
                raise ValueError("transfer")

            if outside:
                for k, v, (a, b) in zip(fixed, q[5:], base.bounds[5:], strict=True):
                    fixed[k] = np.clip(v, a, b)
                    wrist_max = max(wrist_max, abs(fixed[k] - v))
                p.ex.forward(d, dict(zip(keys, seed)) | fixed)

            def err(z):
                d.qpos[idx] = z
                d.qpos[dep] = m.qpos0[dep] + (
                    coef * (d.qpos[masters] - m.qpos0[masters])[:, None] ** np.arange(5)
                ).sum(1)
                mj.mj_kinematics(m, d)
                return delta()

            z = seed
            if continuous:
                from palm_continuation import follow

                changed += 1
                guess = None if prev is None else prev[0]
                if predict and prev is not None:
                    guess = prev[0] + (seed - prev[2])
                    seed_peak = max(seed_peak, np.degrees(max(abs(seed - prev[2]))))
                if barrier:
                    from palm_barrier import feasible

                    def clear(angles):
                        err(angles)
                        xb, Rb = host(d, "scapula_" + side)
                        T = Rb @ initial_R.T
                        blade.setTransform(fcl.Transform(T, xb - T @ initial_x))
                        return not fcl.collide(
                            rib, blade, fcl.CollisionRequest(), fcl.CollisionResult()
                        )

                    z = None
                    guesses = [seed] if prev is None else [guess, prev[0], seed]
                    for guess0 in guesses:
                        z = feasible(err, clear, seed, bounds, guess0)
                        if z is not None:
                            break
                else:
                    z = follow(err, seed, bounds, guess)
                    if dual:
                        alt = follow(err, seed, bounds, None)
                        options = [
                            candidate for candidate in (z, alt) if candidate is not None
                        ]
                        if options:
                            z = min(
                                options,
                                key=lambda y: (
                                    np.linalg.norm(y - seed)
                                    + (
                                        0
                                        if guess is None
                                        else np.linalg.norm(y - guess)
                                    )
                                ),
                            )
                if z is None:
                    bad += 1
                    prev = None
                    continue
            elif outside or (seed < lo).any() or (seed > hi).any():
                changed += 1
                res = minimize(
                    lambda z: 0.5 * np.sum((z - seed) ** 2),
                    np.clip(seed, lo, hi),
                    jac=lambda z: z - seed,
                    bounds=bounds,
                    method="SLSQP",
                    constraints=[dict(type="eq", fun=err)],
                    options={"ftol": 1e-11, "maxiter": 80},
                )
                z = res.x
                if recover and (
                    not res.success
                    or max(abs(err(z))) > 1e-8
                    or (z < lo).any()
                    or (z > hi).any()
                ):
                    from scipy.optimize import least_squares

                    fallback += 1
                    res = least_squares(
                        err,
                        np.clip(seed, lo, hi),
                        bounds=(lo, hi),
                        ftol=1e-12,
                        gtol=1e-12,
                        xtol=1e-12,
                        max_nfev=160,
                    )
                    z = res.x
                if not res.success:
                    bad += 1
                    prev = None
                    continue
            pose = dict(zip(keys, z)) | fixed
            p.ex.forward(d, pose)
            diff = delta()
            if max(abs(diff)) > 1e-8 or (z < lo).any() or (z > hi).any():
                bad += 1
                prev = None
                continue
            ok += 1
            worst = np.maximum(
                worst,
                [
                    np.linalg.norm(diff[:3]) * 1000,
                    np.degrees(np.linalg.norm(diff[3:])),
                    *np.degrees(abs(z[-2:] - seed[-2:])),
                ],
            )
            L = p.source(np.array([pose[k + "_" + side] for k in p.keys]))[0]
            if dual:
                peak_offset = max(peak_offset, np.degrees(max(abs(z - seed))))
                rotations = [
                    host(d, name + "_" + side)[1]
                    for name in ("scapula", "humerus", "radius")
                ]
                if prev is not None:
                    if np.degrees(max(abs(prev[0] - z))) > peak:
                        axis = keys[np.argmax(abs(prev[0] - z))]
                    bone = np.maximum(
                        bone,
                        np.degrees(
                            [
                                Rotation.from_matrix(y @ x.T).magnitude()
                                for x, y in zip(prev[3], rotations)
                            ]
                        ),
                    )
                base_id = base.m.geom("scapula_" + side).id
                T = base.d.geom_xmat[base_id].reshape(3, 3) @ R0.T
                blade.setTransform(fcl.Transform(T, base.d.geom_xpos[base_id] - T @ x0))
                raw_hits += int(
                    fcl.collide(
                        rib, blade, fcl.CollisionRequest(), fcl.CollisionResult()
                    )
                    > 0
                )
            if prev is not None:
                peak = max(peak, np.degrees(max(abs(prev[0] - z))))
                traces.append(1000 * abs(prev[1] - L))
            if predict:
                T = d.geom_xmat[gid].reshape(3, 3) @ R0.T
                blade.setTransform(fcl.Transform(T, d.geom_xpos[gid] - T @ x0))
                hit = (
                    fcl.collide(
                        rib, blade, fcl.CollisionRequest(), fcl.CollisionResult()
                    )
                    > 0
                )
                if ok % 100 == 1:
                    fresh, _ = mesh(m, d, "scapula_" + side)
                    if hit != (
                        fcl.collide(
                            rib, fresh, fcl.CollisionRequest(), fcl.CollisionResult()
                        )
                        > 0
                    ):
                        raise ValueError("transform")
                collisions += int(hit)
            prev = (z, L, seed, rotations if dual else None)
    return dict(
        side=side,
        **(
            dict(
                raw_intersections=raw_hits,
                worst_axis=axis,
                max_offset_deg=peak_offset,
                blade_step_deg=bone[0],
                humerus_step_deg=bone[1],
                radius_step_deg=bone[2],
            )
            if dual
            else {}
        ),
        **(
            dict(rib_intersections=collisions, raw_peak_step_deg=seed_peak)
            if predict
            else {}
        ),
        **(
            dict(max_wrist_correction_deg=np.degrees(wrist_max), fallback=fallback)
            if recover
            else {}
        ),
        frames=ok + bad + skip,
        solved=ok,
        attempted_changes=changed,
        failed=bad,
        wrist_excluded=skip,
        max_mm=worst[0],
        max_deg=worst[1],
        elbow_change_deg=worst[2],
        pronation_change_deg=worst[3],
        peak_joint_step_deg=peak,
        source_long_peak_step_mm=max(traces),
    )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(
        Path(sys.argv[2]),
        "palm_" + sys.argv[3],
        [
            audit(
                Path(sys.argv[1]),
                files,
                sys.argv[3],
                recover=sys.argv[4:] == ["--recover"],
                continuous=sys.argv[4:] == ["--continuous"],
                predict=sys.argv[4:] == ["--predict"],
                dual=sys.argv[4:] == ["--dual"],
                barrier=sys.argv[4:] == ["--barrier"],
            )
        ],
    )
