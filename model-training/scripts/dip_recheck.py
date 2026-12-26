"""Cross-check saved observations against the endpoint and control summaries."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_backward import BackwardTrial
from stand_regulate import Controller


def check(folder):
    e = BackwardTrial(posture="girdle", horizon=150)
    try:
        e.reset(seed=7)
        c = Controller(e)
        m, d = e.m, e.fk
        results = {}
        for key in [
            "feedback-0.5-backward",
            "feedback-0.25-backward",
            "dip-0.5",
            "dip-0.25",
        ] + [
            f"{group}-{mode}"
            for group in ("matched", "frozen")
            for mode in ("direct", "offset", "preference", "odds")
        ]:
            with np.load(folder / (key + ".npz")) as z:
                states = z["obs"]
                u = z["commands"]
                requests = z.get("requests", None)
            report = json.loads((folder / (key + ".json")).read_text())
            if states.shape != (len(u) + 1, 1154) or not np.isfinite(states).all():
                raise ValueError(key)
            speeds = []
            drops = []
            diff = []
            angle = []
            for i, x in enumerate(states):
                d.qpos[:] = x[: m.nq]
                d.qvel[:] = x[m.nq : m.nq + m.nv]
                mj.mj_forward(m, d)
                v = np.empty(6)
                mj.mj_objectVelocity(
                    m, d, mj.mjtObj.mjOBJ_BODY, m.body("torso").id, v, 0
                )
                speeds.append(float(np.linalg.norm(v[:3])))
                if not i:
                    z0 = d.subtree_com[1, 2]
                drops.append(float((z0 - d.subtree_com[1, 2]) * 1000))
                angle.append(
                    np.degrees([d.joint("knee_angle_" + s).qpos[0] for s in "rl"])
                )
                if requests is not None and i < len(u):
                    diff.append(np.clip(c.base + u[i], 0, 1) - c.base - c.action(d))
            n = report["valid"]
            if n not in [len(u), len(u) - 1]:
                raise ValueError(key)
            r = {
                "valid": n,
                "endpoint_torso_rad_s": speeds[n],
                "peak_valid_torso_rad_s": max(speeds[: n + 1]),
            }
            if requests is not None:
                np.testing.assert_allclose(
                    np.array(report["trace"])[:, 3:5], angle[1:], atol=2e-5
                )
                if n < 8:
                    raise ValueError("common prefix")
                r.update(
                    raw_80ms_rms=float(
                        np.sqrt(np.mean(requests[:8].astype(float) ** 2))
                    ),
                    delta_feedback_80ms_rms=float(
                        np.sqrt(np.mean(np.array(diff[:8]) ** 2))
                    ),
                )
            else:
                if key.startswith("dip"):
                    ref = np.array(report["trace"])[:, 2]
                    np.testing.assert_allclose(
                        np.array(report["trace"])[:, 3:5], angle[1 : n + 1], atol=2e-5
                    )
                else:
                    ref = -np.array(report["trajectory"])[:, 4]
                np.testing.assert_allclose(drops[1 : n + 1], ref, atol=0.00025)
            print(key, r, flush=True)
            results[key] = r
        return results
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    (a.folder / "recheck.json").write_text(
        json.dumps(check(a.folder), indent=2, allow_nan=False) + "\n"
    )
