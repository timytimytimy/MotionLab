"""Replay rejected CPU144 action prefixes. Report native normal work separately."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from body_rollout import arms
from body_variant import AC, SC
from rib_native import RIB, RibTrial
from squat_env import SquatEnv
from stand_verify import witness


def inspect(env):
    m = env.m
    b, _, *_ = env.session.cache["reset"]
    d = mj.MjData(m)
    d.qpos[:] = env.fk.qpos
    mj.mj_forward(m, d)
    b.routes.apply(m, d)
    ids = [m.geom(n).id for n in [RIB, "scapula_r", "scapula_l"]]
    if any(m.geom_contype[g] or m.geom_conaffinity[g] for g in ids) or any(
        {a, b0} in ({ids[0], ids[1]}, {ids[0], ids[2]})
        for a, b0 in zip(m.pair_geom1, m.pair_geom2, strict=True)
    ):
        raise ValueError("host has other contacts")
    ix = [m.joint(k + "_r").dofadr[0] for k in SC + AC]
    R = np.vstack(
        [arms(m, d, np.eye(m.nv))[b.ids], env.session.live.joint.matrix(m, d)]
    )[:, ix]
    return np.any(abs(R) > 1e-8, axis=1)


def trial(e, commands, mode):
    e.reset(seed=7)
    native = isinstance(e, RibTrial)
    c = e.session.clock
    knee = e.session.live.knee
    mask = inspect(e)
    if mask.sum() != 19:
        raise ValueError("inventory")
    a = commands.copy()
    if mode == "only":
        a[:, ~mask] = 0
    if mode == "omit":
        a[:, mask] = 0
    rows = [[0, *c.gaps]]
    max_slip = max_err = 0
    stable = 0
    stop = 0
    for i, u in enumerate(a):
        _, _, term, cut, info = e.step(u)
        if info["valid_transition"]:
            stable += int(info["stable"])
            rows.append([10 * (i + 1), *c.gaps])
            max_slip = max(max_slip, info["slip_m"] * 1000)
            max_err = max(max_err, abs(info["momentum_error_Ns"]))
        if term or cut:
            stop = info.get("substep", c.steps) * e.m.opt.timestep * 1000
            break
    contacts = e.surface.rows if native else []
    h = e.m.opt.timestep

    def summary(side):
        data = [(t, g, f, v) for t, s, g, f, v in contacts if side == s]
        return {
            "onset_ms": data[0][0] if data else None,
            "peak_N": max((f for _, _, f, _ in data), default=0),
            "work_J": sum(f * v * h for _, _, f, v in data),
            "impulse_Ns": sum(f * h for _, _, f, v in data),
        }

    return {
        "mode": mode,
        "native": native,
        "ms": 1000 * h,
        "valid": len(rows) - 1,
        "stable": stable,
        "gap_mm": np.round(rows, 8).tolist(),
        "min_mm": c.rib_gap.minimum.tolist(),
        "stop_ms": stop,
        "reason": info["reason"] if stop else "prefix_end",
        "strict_pairs": witness(e) if info["reason"].startswith("scapula_rib") else [],
        "error_Ns": max_err,
        "slip_mm": max_slip,
        "solver_max": np.max(np.abs(knee.rows), axis=0)[:3].tolist(),
        "contact_error": e.surface.max_error if native else 0,
        "l": summary("l"),
        "r": summary("r"),
    }


def replay(private, folder, name, ms, native):
    with np.load(private / (name + ".rejected.npz")) as z:
        if z["posture"].item() != name or z["commands"].shape != (5, 1, 438):
            raise ValueError("CPU144 prefix")
        commands = z["commands"][:, 0]
    e = (RibTrial if native else SquatEnv)(posture=name, horizon=8, ms=ms)
    try:
        modes = (
            ["all", "only", "omit"]
            if not native and name == "girdle" and ms == 0.5
            else ["all"]
        )
        for mode in modes:
            r = trial(e, commands, mode)
            key = f"{name}-{'native' if native else 'bare'}-{ms}-{mode}"
            print(
                key,
                r["valid"],
                r["stop_ms"],
                r["reason"],
                r["min_mm"],
                r["r"],
                flush=True,
            )
            (folder / (key + ".json")).write_text(
                json.dumps(r, indent=2, allow_nan=False) + "\n"
            )
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    o = p.parse_args()
    o.folder.mkdir(exist_ok=True, parents=True)
    for ms, native in [(0.5, True), (0.25, True), (0.5, False)]:
        for name in ("girdle", "source"):
            replay(o.private, o.folder, name, ms, native)
