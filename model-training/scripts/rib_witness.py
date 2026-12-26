"""Independent geometric witnesses for a rejected candidate, never a replacement step."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from rib_backward import K_N_M, DiscreteTrial
from rib_blade import measure, mesh
from rib_native import RIB
from stand_balance import Gap
from surface_distance import nearest


def bracket(hit):
    # The first sampled contact bracket, without assuming uniqueness along the sweep.
    if hit(0) or not hit(1):
        raise ValueError("expected separated start and colliding end")
    j = next(j for j in range(1, 17) if hit(j / 16))
    lo, hi = (j - 1) / 16, j / 16
    for _ in range(16):
        mid = (lo + hi) / 2
        if hit(mid):
            hi = mid
        else:
            lo = mid
    return lo, hi


def inspect(m, z):
    probe = Gap(m)

    def pose(f):
        q = z["q"].copy()
        mj.mj_integratePos(m, q, z["delta"], float(f))
        return q

    np.testing.assert_array_equal(pose(1), z["q_candidate"])
    dt = float(z["h"])
    start = np.array(probe(pose(0)))
    np.testing.assert_allclose(start, 1000 * z["gap"], atol=1e-9, rtol=0)
    d = probe.d
    rib = mesh(m, d, RIB)
    side = "r"
    _, blades = mesh(m, d, "scapula_" + side)
    distance, a, b = nearest(rib[1], blades)
    np.testing.assert_allclose(distance, z["gap"][1], rtol=0, atol=1e-10)
    normal = (b - a) / distance
    # Rebuild the separation speed from two different world-point Jacobians.
    Js = []
    for point, name in ((a, RIB), (b, "scapula_" + side)):
        J = np.zeros((3, m.nv))
        mj.mj_jac(m, d, J, None, point, m.geom(name).bodyid[0])
        Js.append(J)
    axis = normal @ (Js[1] - Js[0])
    np.testing.assert_allclose(axis, z["start"][1], atol=1e-8, rtol=0)
    travel = float(axis @ z["delta"])
    tangent_end = distance + travel
    cap = float(z["margin"][1] * K_N_M)
    trial = float(z["F"][1])
    if z["refined"] or tangent_end >= 0 or trial <= cap:
        raise ValueError("different failure mechanism")
    np.testing.assert_allclose(trial, cap - K_N_M * tangent_end, atol=1e-7, rtol=0)
    end = probe(pose(1))
    check = measure(m, d, side, mesh(m, d, RIB))
    if check["strict"] <= 0 or check["independent_mm"] != 0 or end[0] <= 0:
        raise ValueError(check)

    def hit(f):
        return probe(pose(f))[1] <= 0

    lo, hi = bracket(hit)
    # Probe the geometric interpolation only. Time is not integrated or advanced.
    trace = [[i / 16, *probe(pose(i / 16))] for i in range(17)]
    return {
        "step": int(z["step"]),
        "ms": dt * 1000,
        "start_ms": float(z["time"]) * 1000,
        "initial_mm": start.tolist(),
        "predicted_left_mm": end[0],
        "normal_speed_mm_s": float(axis @ z["v"]) * 1000,
        "linear_end_mm": tangent_end * 1000,
        "contact_fraction": [lo, hi],
        "spring_at_zero_N": cap,
        "tangent_trial_N": trial,
        "accepted": False,
        "strict_pairs": check["strict"],
        "independent_end_mm": check["independent_mm"],
        "initial_error_mm": abs(distance - z["gap"][1]) * 1000,
        "normal_error": float(np.max(abs(axis - z["start"][1]))),
        "columns": ["fraction", "left_mm", "right_mm"],
        "trace": trace,
    }


def run(src):
    env = DiscreteTrial(task="shallow", posture="girdle")
    try:
        env.reset(seed=7)
        out = {}
        for p in sorted(src.glob("*.npz")):
            if not p.stem.startswith(("brake0.", "free0.")):
                continue
            with np.load(p) as z:
                out[p.stem] = inspect(env.m, z)
                print(
                    p.stem,
                    {k: v for k, v in out[p.stem].items() if k != "trace"},
                    flush=True,
                )
        if not out:
            raise ValueError("no captures")
        (src / "witness.json").write_text(
            json.dumps(out, allow_nan=False, indent=2) + "\n"
        )
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
