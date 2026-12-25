"""Private bidirectional retargeting. Minimize worst transition across each available run."""

import os, sys
from pathlib import Path
import numpy as np
import fcl
from kit_routes import inputs, Pair, save
from free_blade import KEYS, host, mj, Rotation, mesh
from palm_barrier import feasible


def minimax(nodes):
    # All rows must be nonempty. Offset is only a tie-breaker after bottleneck.
    if not nodes or any(not row for row in nodes):
        raise ValueError("missing node")
    parents = []
    costs = [(0.0, d) for z, d in nodes[0]]
    for before, after in zip(nodes, nodes[1:]):
        result = [
            min(
                (max(c, max(abs(z - y))), v + d, j)
                for j, ((y, _), (c, v)) in enumerate(zip(before, costs, strict=True))
            )
            for z, d in after
        ]
        parents.append([r[2] for r in result])
        costs = [r[:2] for r in result]
    cur = min(range(len(costs)), key=costs.__getitem__)
    order = [cur]
    for P in parents[::-1]:
        cur = P[cur]
        order.append(cur)
    return order[::-1]


def audit(folder, files, side, *, sweep=False, plan=False, observe=None):
    if plan:
        sweep = True
        cuts = lost = blocked = usable = 0
    p = Pair(folder, True)
    base = Pair(folder, False)
    m, d = p.m, p.d
    keys = [k[:-1] + side for k in KEYS] + [k + "_" + side for k in base.keys[3:5]]
    arm = "capitate_" + side
    bounds = np.array([p.bounds[p.keys.index(k[:-2])] for k in keys])
    idx = [m.joint(k).qposadr[0] for k in keys]
    mask = np.isin(m.eq_obj2id, [m.joint(k).id for k in keys])
    masters = m.jnt_qposadr[m.eq_obj2id[mask]]
    dep = m.jnt_qposadr[m.eq_obj1id[mask]]
    coef = m.eq_data[mask, :5]
    p.ex.forward(d, {})
    blade_name = "scapula_" + side
    x0, R0 = host(d, blade_name)
    rib, _ = mesh(m, d, "torso_geom_13")
    blade, triangles = mesh(m, d, blade_name)

    def update(z):
        d.qpos[idx] = z
        d.qpos[dep] = m.qpos0[dep] + (
            coef * (d.qpos[masters] - m.qpos0[masters])[:, None] ** np.arange(5)
        ).sum(1)
        mj.mj_kinematics(m, d)

    def clear(z):
        update(z)
        x, R = host(d, blade_name)
        T = R @ R0.T
        blade.setTransform(fcl.Transform(T, x - T @ x0))
        return not fcl.collide(
            rib, blade, fcl.CollisionRequest(), fcl.CollisionResult()
        )

    if sweep:
        from blade_sweep import make
        from collections import Counter

        certify = make(m, side, keys, triangles, x0, rib, blade, clear)
        counts = Counter()
    p.muscles = [p.o.getMuscles().get("BIClong")]
    count = bad = middle = complete = edges = 0
    worst = np.zeros(6)
    for model, Q in inputs(files):
        frames = []
        for q in Q[:, [model.joint(k + "_" + side).qposadr[0] for k in base.keys]]:
            base.ex.forward(
                base.d, {k + "_" + side: v for k, v in zip(base.keys, q, strict=True)}
            )
            seed = np.array([base.d.joint(k).qpos[0] for k in keys])
            wrist = {
                k + "_" + side: np.clip(v, a, b)
                for k, v, (a, b) in zip(
                    base.keys[5:], q[5:], base.bounds[5:], strict=True
                )
            }
            p.ex.forward(d, wrist)
            frames.append((seed, wrist, d.qpos.copy(), host(base.d, arm)))
        paths = [[] for _ in frames]
        for reverse in (False, True):
            prev = None
            for i in reversed(range(len(frames))) if reverse else range(len(frames)):
                seed, wrist, pose, (x, R) = frames[i]
                d.qpos[:] = pose

                def err(z):
                    update(z)
                    y, S = host(d, arm)
                    return np.r_[y - x, Rotation.from_matrix(R.T @ S).as_rotvec()]

                guesses = (
                    [seed]
                    if prev is None
                    else [prev[0] + (seed - prev[1]), prev[0], seed]
                )
                if not reverse and prev is not None:
                    guesses = [seed] + guesses[:2]
                z = None
                for guess in guesses:
                    z = feasible(err, clear, seed, bounds, guess)
                    if z is not None:
                        break
                if z is None:
                    prev = None
                    continue
                prev = z, seed
                paths[i].append((z, np.linalg.norm(z - seed)))
        count += len(paths)
        bad += sum(not row for row in paths)
        complete += int(all(paths))
        i = 0
        while i < len(paths):
            if not paths[i]:
                i += 1
                continue
            j = i + 1
            while j < len(paths) and paths[j]:
                j += 1
            if plan:
                from edge_plan import reroute

                choice, cache = reroute(paths[i:j], certify)
                blocked += sum(v != "separated" for v in cache.values())
                if choice is None:
                    cuts += 1
                    lost += j - i
                    i = j
                    continue
                usable += int(i == 0 and j == len(paths))
            else:
                choice = minimax(paths[i:j])
            prev = None
            observed = None
            for k, ix in enumerate(choice, i):
                z = paths[k][ix][0]
                seed, wrist, pose, (x, R) = frames[k]
                q = dict(zip(keys, z)) | wrist
                Bfull = p.ex.forward(d, q)
                if observe is not None:
                    observed = observe(p, side, keys, z, Bfull, observed)
                y, S = host(d, arm)
                dist = np.linalg.norm(y - x)
                turn = Rotation.from_matrix(R.T @ S).magnitude()
                if max(dist, turn) > 2e-8 or not clear(z):
                    raise ValueError("FK")
                bladeR = host(d, blade_name)[1]
                L = p.source(np.array([q[key + "_" + side] for key in p.keys]))[0]
                worst[:3] = np.maximum(
                    worst[:3],
                    [dist * 1e3, np.degrees(turn), np.degrees(max(abs(z - seed)))],
                )
                if prev is not None:
                    a, B, length = prev
                    edges += 1
                    if sweep:
                        counts[certify(a, z)] += 1
                    worst[3:] = np.maximum(
                        worst[3:],
                        [
                            np.degrees(max(abs(z - a))),
                            np.degrees(Rotation.from_matrix(bladeR @ B.T).magnitude()),
                            1e3 * abs(L - length),
                        ],
                    )
                    middle += int(
                        not all(clear(a + t * (z - a)) for t in (0.25, 0.5, 0.75))
                    )
                prev = z, bladeR, L
            i = j
    return dict(
        side=side,
        frames=count,
        **(
            dict(
                rejected_edges=blocked,
                disconnected_runs=cuts,
                rejected_frames=lost,
                connected_clips=usable,
            )
            if plan
            else {}
        ),
        **(
            dict(
                separated=counts["separated"],
                hit=counts["hit"],
                unknown=counts["unknown"],
            )
            if sweep
            else {}
        ),
        missing=bad,
        complete_clips=complete,
        edges=edges,
        interior_hits=middle,
        max_mm=worst[0],
        max_deg=worst[1],
        offset_deg=worst[2],
        step_deg=worst[3],
        blade_step_deg=worst[4],
        long_step_mm=worst[5],
    )


if __name__ == "__main__":
    files = list(map(Path, os.environ["KIT_DEV_FILES"].split(os.pathsep)))
    save(
        Path(sys.argv[2]),
        "graph_" + sys.argv[3],
        [
            audit(
                Path(sys.argv[1]),
                files,
                sys.argv[3],
                sweep=sys.argv[4:] == ["--sweep"],
                plan=sys.argv[4:] == ["--plan"],
            )
        ],
    )
