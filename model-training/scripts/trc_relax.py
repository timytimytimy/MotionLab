"""Find static starts by changing only unobserved finger and shoulder coordinates."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_variant import AC, GH, SC
from native_report import save
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from trc_capacity import capacity
from trc_digits import search
from trc_rig import FRAMES, Rig


def rotation(rig, q, side):
    rig.d.qpos[:] = q
    mj.mj_kinematics(rig.m, rig.d)
    return rig.d.body("humerus_" + side).xmat.reshape(3, 3).copy()


def restore_arm(rig, q, side, goal):
    keys = [key + "_" + side for key in GH]
    ids = [rig.idx[n] for n in keys]
    bounds = np.array([rig.m.joint(n).range for n in keys]).T

    def error(x):
        q[ids] = x
        d = rig.d
        d.qpos[:7] = q[:7]
        rig.ex.forward(d, {n: q[j] for n, j in rig.idx.items()})
        return Rotation.from_matrix(
            d.body("humerus_" + side).xmat.reshape(3, 3) @ goal.T
        ).as_rotvec()

    sol = least_squares(
        error, q[ids], bounds=bounds, gtol=1e-12, ftol=1e-12, xtol=1e-12
    )
    if not sol.success or max(abs(error(sol.x))) > 1e-8:
        raise ValueError("humerus")
    q[:] = rig.d.qpos


def step(rig, q, w):
    keys = [n for n, a in zip(rig.names, w[6:]) if abs(a) > 1e-7]
    sides = {n[-1] for n in keys}
    if len(sides) != 1 or max(abs(w[:6])) > 1e-8:
        raise ValueError(keys)
    side = sides.pop()
    arm = all(k[:-2] in SC + AC + GH for k in keys)
    if arm:
        keys = [k + "_" + side for k in SC + AC]
        goal = rotation(rig, q, side)
    elif not all(k.startswith(("mcp", "md", "pm", "ip_", "mp_", "cmc_")) for k in keys):
        raise ValueError(keys)
    ix = [rig.idx[n] for n in keys]
    low, high = np.array([rig.m.joint(n).range for n in keys]).T - q[ix]

    def pose(dx):
        y = q.copy()
        y[ix] += dx
        if arm:
            restore_arm(rig, y, side, goal)
        return y

    def support(dx):
        rig.forward(pose(dx))
        rig.endpoint()
        return w @ rig.target - np.maximum(w @ rig.M, 0).sum()

    delta = np.zeros(len(ix))
    initial = support(delta)
    g = []
    for i in range(len(ix)):
        dx = np.eye(len(ix))[i] * 1e-5
        a = min(1.0, high[i] / 1e-5)
        b = min(1.0, -low[i] / 1e-5)
        g.append((support(dx * a) - support(-dx * b)) / ((a + b) * 1e-5))
    g = np.array(g)
    g[((low >= 0) & (g > 0)) | ((high <= 0) & (g < 0))] = 0
    if np.linalg.norm(g) < 1e-10:
        raise ValueError(("stationary", keys))
    # Newton step towards the separating plane, backtrack on the nonlinear violation.
    z = -initial * g / (g @ g)
    for k in range(12):
        dx = np.clip(z * 2 ** (-k), low, high)
        try:
            if support(dx) < initial:
                return pose(dx), keys, max(abs(dx))
        except ValueError as exc:
            if str(exc) not in ("humerus", "angle range"):
                raise
    raise ValueError(("no descent", keys))


def run(rig, f, out):
    original = rig.read(f)
    q, hits, base = search(rig, original)
    for k in range(20):
        balanced, res = rig.full(q)
        if k == 0:
            first = res
        print(f, k, res, flush=True)
        if res < 1e-8:
            out.mkdir(exist_ok=True, parents=True)
            np.savez_compressed(
                out / f"dev01_{FRAMES.index(f) + 1}.npz",
                frames=[f],
                qpos=q[None],
                allow_training=False,
            )
            old = rig.rhs - rig.C[:, :420] @ rig.low[:420]
            no_thumb, _ = capacity(rig.G, rig.M[:, :420], old)
            ang = max(
                Rotation.from_matrix(
                    rotation(rig, q, side) @ rotation(rig, original, side).T
                ).magnitude()
                for side in "lr"
            )
            if ang > 1e-8:
                raise ValueError("arm rotation")
            girdle = [rig.idx[n + "_" + s] for n in SC + AC for s in "lr"]
            return {
                "frame": f,
                "steps": k,
                "initial_Nm": first,
                "final_Nm": res,
                "without_thumb_Nm": no_thumb,
                "arm_change_rad": ang,
                "girdle_max_deg": np.degrees(max(abs(q[girdle] - original[girdle]))),
                "thumb_samples": 127,
                "left_before": base[0],
                "right_before": base[5],
                "left_after": hits[0],
                "right_after": hits[5],
                "min_other_hits": min(np.delete(hits, [0, 5])),
            }
        y, names, _d = step(rig, balanced, rig.weights)
        y[:7] = q[:7]
        # Expand along the predicted descent direction until the full LP stops improving.
        best = res
        chosen = None
        for j in range(7):
            z = q.copy()
            ids = [rig.idx[n] for n in names]
            z[ids] += (y[ids] - q[ids]) * 2**j
            if names[0][:-2] in SC + AC:
                side = names[0][-1]
                restore_arm(rig, z, side, rotation(rig, q, side))
            _, err = rig.full(z)
            if err >= best:
                break
            chosen = z
            best = err
            if best < 1e-8:
                break
        if chosen is None:
            raise ValueError("no descent")
        q = chosen
    raise ValueError("not converged")


if __name__ == "__main__":
    folder, lib, source, out, dest = map(Path, sys.argv[1:])
    rig = Rig(folder, lib, source, thumb=True)
    rows = []
    for f in FRAMES:
        rows.append(run(rig, f, out))
        save(dest, "relax", rows)
