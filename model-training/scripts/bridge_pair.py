"""Frozen bridge comparison. Separate a policy request from the 438 actual commands."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from body_rollout import arms
from dip_policy import Dip
from rib_backward import PredictedIntersection

COLUMNS = [
    "ms",
    "drop_mm",
    "vx_mm_s",
    "vz_mm_s",
    "T12_L1_deg",
    "T12_L1_speed_deg_s",
    "gap_l_mm",
    "gap_r_mm",
    "ankle_r_deg",
    "knee_r_deg",
    "hip_r_deg",
    "support_N",
    "err_Ns",
    "slip_mm",
    "bottom",
    "lock",
    "geometry_retries",
    "contact_J",
]


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False) + "\n")


def angle(d, name):
    return float(np.degrees(d.joint(name).qpos[0]))


def row(b, info):
    d = b.fk
    return [
        b.elapsed * 10,
        1000 * (b.z0 - b.com[2]),
        b.vcom[0] * 1000,
        b.vcom[2] * 1000,
        angle(d, "T12_L1_FE"),
        np.degrees(d.joint("T12_L1_FE").qvel[0]),
        *b.session.clock.gaps,
        *[angle(d, n + "_r") for n in ("ankle_angle", "knee_angle", "hip_flexion")],
        info["support_N"],
        info["momentum_error_Ns"],
        1000 * info["slip_m"],
        int(b.bottom),
        b.lock,
        len(b.session.live.knee.geometry_retries),
        info["contact_balance_J"],
    ]


GROUPS = (("glmax2_r", 0), ("vaslat_r", 1), ("semimem_r", 1), ("soleus_r", 2))


class RightLeg:
    """Measure each substep on the reduced coordinates, then aggregate accepted windows."""

    def __init__(self, b):
        self.b = b
        self.muscle = b.session.cache["reset"][0]
        self.knee = b.session.live.knee
        self.force_step = self.muscle.case.step
        self.solve = self.knee.step
        self.axes = [
            self.knee.ids[b.m.joint(n + "_r").dofadr[0]]
            for n in ("hip_flexion", "knee_angle", "ankle_angle")
        ]
        self.ids = [(b.session.names.index(name), j) for name, j in GROUPS]
        for (name, _), (i, _) in zip(GROUPS, self.ids, strict=True):
            if self.muscle.case.names[i] != name:
                raise ValueError("order")
        self.steps = []
        self.samples = []
        self.columns = [
            "ms",
            "hip_Nm",
            "knee_Nm",
            "ankle_Nm",
            *[name + "_" + k for name, _ in GROUPS for k in ("N", "Nm", "activation")],
            "max_error_Nm",
        ]

    def force(self, *args, **kwargs):
        result = self.force_step(*args, **kwargs)
        self.tension = result[1].copy()
        return result

    def measure(self, m, d):
        R = arms(m, d, np.eye(m.nv))[self.muscle.ids]
        self.solve(m, d)
        B = self.knee.P[:, self.axes]
        tau = (R @ B) * self.tension[:, None]
        err = np.max(abs(tau.sum(0) - B.T @ d.qfrc_applied))
        if not np.isfinite(err) or err > 1e-7:
            raise ValueError("unbalanced muscle moment")
        self.steps.append(
            [
                *tau.sum(0),
                *[x for i, j in self.ids for x in (self.tension[i], tau[i, j])],
                err,
            ]
        )

    def finish(self, o):
        a = np.asarray(self.steps)
        if len(a) != self.b.session.live.repeat:
            raise ValueError("incomplete force window")
        x = a.mean(0)
        self.samples.append(
            [
                10 * self.b.elapsed,
                *x[:3],
                *[
                    z
                    for k, (i, _) in enumerate(self.ids)
                    for z in (*x[3 + 2 * k : 5 + 2 * k], o[271 + i])
                ],
                max(a[:, -1]),
            ]
        )
        self.steps.clear()


def run(folder, ms, donor=None):
    key = f"closed-{ms}" if donor is None else f"fixed-{donor}-at-{ms}"
    with np.load(folder / "decoder.npz") as z:
        prior = dict(z)
    if str(prior["task"]) != "bridge" or int(prior["horizon"]) != 200:
        raise ValueError("fixture")
    actor = np.load(folder / "middle11.npy")
    e = Dip(prior, ms)
    b = e.body
    try:
        o, _ = e.reset(seed=7)
        if donor is not None:
            with np.load(folder / f"closed-{donor}.npz") as z:
                fixed = z["commands"].copy()
                np.testing.assert_array_equal(z["initial"], e.raw)
                np.testing.assert_array_equal(z["bias"], b.bias)
                np.testing.assert_array_equal(z["names"], b.session.names)
        rows = []
        states = [e.raw]
        requests = []
        commands = []
        s = b.surface
        base = s.refine
        step = b.step

        def refine(m, d, P, a):
            try:
                return base(m, d, P, a)
            except PredictedIntersection:
                h = m.opt.timestep
                np.savez_compressed(
                    folder / (key + ".candidate.npz"),
                    q=d.qpos,
                    v=d.qvel,
                    delta=h * (d.qvel + h * (s.advance @ a)),
                    q_candidate=s.probe.d.qpos,
                    J=s.J,
                    start=s.start,
                    gap=s.gaps,
                    F=s.force(a),
                    speed=s.speed,
                    margin=s.margin,
                    time=float(d.time),
                    step=b.session.clock.steps + 1,
                    h=h,
                    refined=int(not np.array_equal(s.start, s.J)),
                )
                raise

        def observe(a):
            commands.append(a.copy())
            return step(a)

        leg = RightLeg(b)
        with (
            patch.object(s, "refine", refine),
            patch.object(b, "step", observe),
            patch.object(leg.muscle.case, "step", leg.force),
            patch.object(leg.knee, "step", leg.measure),
        ):
            count = b.horizon if donor is None else len(fixed)
            for i in range(count):
                if donor is None:
                    if i in (
                        20,
                        40,
                        60,
                        75,
                        80,
                        85,
                        90,
                        91,
                        92,
                        110,
                        130,
                        150,
                        160,
                        161,
                    ):
                        write(folder / f"state-{ms}-{i}.json", b.checkpoint())
                    a = actor @ o[:2]
                    requests.append(a)
                    o, _, stop, cut, info = e.step(a)
                    raw = e.raw
                else:
                    raw, _, stop, cut, info = b.step(fixed[i])
                if info["valid_transition"]:
                    leg.finish(raw)
                    states.append(raw)
                    rows.append(row(b, info))
                if stop or cut:
                    break
                if b.elapsed % 20 == 0:
                    print(key, b.elapsed, np.round(rows[-1][1:9], 4), flush=True)
        if donor is not None:
            np.testing.assert_array_equal(commands, fixed[: len(commands)])
        c = b.session.clock
        j = b.m.joint("T12_L1_FE")
        out = {
            "ms": ms,
            "donor": donor,
            "valid": len(rows),
            "attempts": len(commands),
            "stop_ms": c.steps * ms,
            "reason": info["reason"] if stop or cut else "prefix_end",
            "failure": info.get("failure"),
            "success": info["success"],
            "range_deg": np.degrees(j.range).tolist(),
            "final_T12_L1_deg": angle(b.session.live.boundary[1], "T12_L1_FE"),
            "peak_drop_mm": max(x[1] for x in rows),
            "lock_max": max(x[15] for x in rows),
            "retries": len(b.session.live.knee.geometry_retries),
            "peak_side_J": s.peak,
        }
        print(key, out, flush=True)
        out.update(trace=np.round(rows, 12).tolist(), columns=COLUMNS)
        write(folder / (key + ".json"), out)
        write(
            folder / ("loads-" + key + ".json"),
            {"columns": leg.columns, "trace": np.round(leg.samples, 12).tolist()},
        )
        np.savez_compressed(
            folder / (key + ".npz"),
            commands=commands,
            obs=states,
            initial=states[0],
            requests=requests,
            bias=b.bias,
            names=b.session.names,
        )
        if (
            donor is None
            and ms == 0.5
            and out["reason"] == "invalid predicted shoulder gap"
        ):
            from rib_witness import inspect

            with np.load(folder / (key + ".candidate.npz")) as z:
                write(folder / "witness.json", inspect(b.m, z))
    finally:
        e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--ms", type=float, choices=[0.5, 0.25], required=True)
    p.add_argument("--donor", type=float, choices=[0.5, 0.25])
    a = p.parse_args()
    run(a.folder, a.ms, a.donor)
