"""Frozen hand poses: separate inertia from the native contact reference."""

import copy
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from digit_inertia import fingers
from handle_meter import meter, mounted
from handle_reset import place
from native_report import save


def models(m):
    ids = list(fingers(m))
    if len(ids) != 15:
        raise ValueError(len(ids))
    variants = {}
    for mode in ("host", "no_rotor", "raw", "both"):
        v = copy.copy(m)
        if mode in ("raw", "both"):
            from body_cpu import fixture

            spec = fixture()
            spec.compiler.boundinertia = 0
            raw = spec.compile()
            for i in ids:
                v.body_inertia[i] = raw.body(m.body(i).name).inertia
        if mode in ("no_rotor", "both"):
            v.dof_armature[np.isin(v.dof_bodyid, ids)] = 0
        mj.mj_setConst(v, mj.MjData(v))
        variants[mode] = v
    for target, source in [("host", "both"), ("both", "host")]:
        v = copy.copy(variants[target])
        v.body_invweight0[ids] = variants[source].body_invweight0[ids]
        variants[target + "_cross"] = v
    return variants


def audit(mm, ms):
    m, d = mounted(mm)
    place(m, d)
    m.opt.timestep = ms * 0.001
    rod = m.geom("rod").id
    variants = models(m)
    peak = 0
    samples = {}
    for i in range(round(300 / ms)):
        q = d.qpos.copy()
        mj.mj_step(m, d)
        if d.warning.number.any():
            raise RuntimeError(d.time)
        depth = meter(m, d, rod)[4]
        if depth > peak:
            peak = depth
            samples["peak"] = (i * ms, q)
        if i == round(290 / ms):
            samples["late"] = (i * ms, q)
    for when, (t, q) in samples.items():
        ref = None
        for mode, v in variants.items():
            z = mj.MjData(v)
            z.qpos[:] = q
            z.mocap_pos[:] = d.mocap_pos
            z.mocap_quat[:] = d.mocap_quat
            mj.mj_inverse(v, z)
            if z.warning.number.any():
                raise RuntimeError(t)
            c = [c for c in z.contact if rod in c.geom and c.efc_address >= 0]
            key = [(*p.geom, p.dist) for p in c]
            if not key:
                raise ValueError("no active contacts")
            if ref is None:
                ref = key
            np.testing.assert_allclose(key, ref, atol=1e-12, rtol=0)
            f = meter(v, z, rod)
            yield {
                "mm": mm,
                "ms": ms,
                "when": when,
                "t_ms": t,
                "mode": mode,
                "contacts": len(c),
                "depth_mm": f[4],
                "normal_N": f[3],
                "net_N": f[6],
                "max_R": max(z.efc_R[p.efc_address] for p in c),
            }


if __name__ == "__main__":
    mm = int(sys.argv[2])
    save(
        Path(sys.argv[1]),
        f"fixed_{mm}",
        [r for ms in (1, 0.5, 0.25) for r in audit(mm, ms)],
    )
