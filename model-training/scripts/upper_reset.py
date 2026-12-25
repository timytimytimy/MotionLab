"""One shared bar tangent to the outermost thorax or scapular hull. No support forces."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from blade_contact import onset
from upper_contact import AC, SC, Exact, build, meshes, save, signed, sweep
from upper_reach import JOINTS, endpoints, fit


def solve(folder, records, *, continuation=False):
    previous = {}
    ex = build(folder)
    link = Exact(folder)
    d = mj.MjData(ex.m)
    src = mj.MjData(link.m)
    for deg in (0, 30, 60, 90):
        link.forward(src, {"shoulder_elv_" + s: np.deg2rad(deg) for s in "rl"})
        q = {k + "_" + s: src.joint(k + "_" + s).qpos[0] for s in "rl" for k in SC + AC}
        for n in ex.names:
            if n.startswith(("mcp", "pm", "md")) and "flexion" in n:
                q[n] = 0.6
            if n.startswith("cmc_flexion"):
                q[n] = 0.7
        B = ex.forward(d, q)
        R = d.body("torso").xmat.reshape(3, 3).copy()
        base = d.body("torso").xpos.copy()
        for a in list(sweep(ex, d, B, deg)):
            if a["face"] != "back" or a["level"] not in (2, 4):
                continue
            rows = [
                r
                for r in records
                if int(r["chart_deg"]) == deg
                and r["face"] == "back"
                and int(r["level"]) == a["level"]
                and not int(r["fixed"])
            ]
            if len(rows) != 2 or {r["side"] for r in rows} != {"r", "l"}:
                raise ValueError("coverage")
            pose = q | {
                j + "_" + r["side"]: np.deg2rad(float(r[j]))
                for r in rows
                for j in JOINTS
            }
            y = a["height_mm"] / 1000
            u0 = -a["x_mm"] / 1000

            def evaluate(pose, u, y=y, base=base, R=R, u0=u0):
                ex.forward(d, pose)
                clouds = {
                    b: v
                    for b, _, v in meshes(ex.m, d, base, R)
                    if b.startswith("scapula_")
                }
                return max([u0] + [onset(v, y, False) for v in clouds.values()]), {
                    b[-1]: 1000 * signed(v, -u, y, False).min()
                    for b, v in clouds.items()
                }

            u, old = evaluate(pose, u0)
            for r in rows:
                np.testing.assert_allclose(
                    old[r["side"]], float(r["blade_mm"]), atol=1e-5
                )
            if continuation and a["level"] in previous:
                arm, u = previous[a["level"]]
                pose.update(arm)
            for it in range(12):
                goals = {}
                for s, sign in zip("rl", [1, -1], strict=True):
                    goals[s] = (
                        base
                        + np.array([[-u, y, sign * (0.39 - z)] for z in [-0.09, 0.09]])
                        @ R.T
                    )
                    pose.update(fit(ex, d, pose, s, goals[s], False, warm=True))
                target, dist = evaluate(pose, u)
                if abs(target - u) < 1e-9 or it == 11:
                    break
                u = target
            if continuation:
                previous[a["level"]] = (
                    {j + "_" + s: pose[j + "_" + s] for s in "rl" for j in JOINTS},
                    u,
                )
                # Reproject the bar only. Measure actual end errors after the correction.
                if target > u:
                    goals = {s: g + (u - target) * R[:, 0] for s, g in goals.items()}
                    u = target
                    target, dist = evaluate(pose, u)
            for s in "rl":
                yield dict(
                    chart_deg=deg,
                    level=a["level"],
                    side=s,
                    shift_mm=1000 * (u - u0),
                    iterations=it + 1,
                    remaining_mm=1000 * (target - u),
                    old_mm=old[s],
                    vertex_mm=dist[s],
                    err_mm=1000
                    * np.linalg.norm(endpoints(d, s) - goals[s], axis=1).max(),
                    **{j: np.rad2deg(pose[j + "_" + s]) for j in JOINTS},
                )


if __name__ == "__main__":
    out = Path(sys.argv[2])
    with (out / "reach.csv").open() as f:
        records = list(csv.DictReader(f))
    mode = sys.argv[3]
    if mode not in ("reset", "continuation"):
        raise ValueError(mode)
    save(
        out,
        mode,
        list(solve(Path(sys.argv[1]), records, continuation=mode == "continuation")),
    )
