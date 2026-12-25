"""Paired native repeats with the same recruited start and activation commands."""

import copy
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from body_cpu import fixture
from body_session import Live
from foot_mobility import replace
from joint_start import Joint
from native_contact import integrate
from native_report import save
from shoulder_seed import Transfer
from support_clock import Clock


class Trial(Joint):
    def __init__(self, folder, mode):
        super().__init__(folder)
        self.mode = mode

    def recruit_all(self, b, m, d, *args):
        act = super().recruit_all(b, m, d, *args)
        spec = fixture()
        spec.compiler.boundinertia = 0
        alt = spec.compile()
        if self.mode in ("host_cross", "both_cross"):
            other = copy.copy(m)
            replace(other, alt, "both" if self.mode == "host_cross" else "host")
            mj.mj_setConst(other, mj.MjData(other))
        replace(m, alt, self.mode.split("_cross")[0])
        mj.mj_setConst(m, mj.MjData(m))
        if self.mode in ("host_cross", "both_cross"):
            # Isolate contact weight on the loaded distal bodies only. Never use in training.
            for side in "rl":
                for bone in ("calcn", "toes"):
                    idx = m.body(bone + "_" + side).id
                    m.body_invweight0[idx] = other.body_invweight0[idx]
        self.start = np.r_[d.qpos, d.qvel, act, self.codes]
        self.inv = m.body("toes_r").invweight0[0]
        return act


def run(folder, lib, ms, mode):
    clock = Clock()
    j = Trial(folder, mode)
    drive = Live(j, 3, "left_half")
    stats = []

    def after(m, d, t):
        clock.after(m, d, t)
        stats.append(
            [np.rad2deg(d.joint("mtp_angle_" + side).qpos[0]) for side in "rl"]
        )

    gen = integrate(
        folder,
        lib,
        ms,
        "elliptic",
        30,
        j,
        joint_start=True,
        initial_pose=Transfer(folder, chart="source"),
        preserve_chart=True,
        before_step=clock.before,
        observer=after,
        excitation=drive,
        interactive=True,
    )
    try:
        next(gen)
        for i, u in enumerate(
            [np.ones(436), np.zeros(436), np.linspace(0.05, 0.95, 436)], 1
        ):
            k, d, stop, end = gen.send(u)
            if stop or end != (i == 3) or k != clock.n * i:
                raise ValueError("invalid run")
            feet = clock.finish(i)[-2:]
            yield {
                "mode": mode,
                "ms": ms,
                "window": i,
                "support_N": sum(r["avg_N"] for r in feet),
                "peak_mm": max(r["floor_peak_mm"] for r in feet),
                "peak_toe_deg": np.abs(stats[-clock.n :]).max(),
                "root_z_m": d.qpos[2],
                "toe_invweight": j.inv,
            }
    finally:
        gen.close()
    return j.start


def sweep(folder, lib, ms, cross=False):
    start = yield from run(folder, lib, ms, "host")
    for mode in (
        ("host_cross", "both_cross") if cross else ("floor_only", "rotor_only", "both")
    ):
        other = yield from run(folder, lib, ms, mode)
        np.testing.assert_array_equal(start, other)


if __name__ == "__main__":
    folder, lib, out, ms = sys.argv[1:5]
    cross = sys.argv[5:] == ["cross"]
    save(
        Path(out),
        ("cross_" if cross else "native_") + ms,
        list(sweep(Path(folder), lib, float(ms), cross)),
    )
