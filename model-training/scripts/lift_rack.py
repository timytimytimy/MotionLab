"""Opt-in paired bench probe, gated by CPU 139 controls. Never loaded in training."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from lift_capacity import prepare
from lift_index import plan
from lift_receipt import clearance, summarize
from lift_review import read, same
from lift_station import SUPPORT, Station
from lift_transfer import trial
from lift_wrist import setup
from native_report import save
from trc_grasp import hand

CONTROL = Path(__file__).resolve().parents[1] / "handbook" / "cpu-v139"


class BenchRack(Station):
    """Reuse the two fixed horizontal supports. Only change mocap poses at reset."""

    enabled = False

    def place(self, m, d, q):
        super().place(m, d, q)
        if self.variant != "bench":
            raise ValueError("bench only")
        if self.enabled:
            # Cylinder axis is Y. Each capsule axis is X. The upper surfaces
            # are tangent at reset. No preload, commanded motion or weld.
            axis = d.geom_xmat[self.geom].reshape(3, 3)[:, 2]
            if abs(abs(axis[1]) - 1) > 1e-12 or abs(self.pose[1]) > 1e-10:
                raise ValueError("shaft alignment")
            for name, g, y in zip(SUPPORT, self.blocks, (-0.9, 0.9), strict=True):
                j = m.body(name).mocapid[0]
                if j < 0 or abs(y) >= m.geom_size[self.geom, 1]:
                    raise ValueError("support layout")
                z = self.pose[2] - m.geom_size[self.geom, 0] - m.geom_size[g, 0]
                d.mocap_pos[j] = [self.pose[0], y, z]
            mj.mj_forward(m, d)
            if abs(clearance(m, d, self)) > 1e-7:
                raise ValueError("initial gap")
        self.fixed = d.mocap_pos.copy(), d.mocap_quat.copy()

    def human_force(self, m, d, h):
        poses = (d.mocap_pos, d.mocap_quat)
        for current, initial in zip(poses, self.fixed, strict=True):
            if not np.array_equal(current, initial):
                raise ValueError("moving support")
        result = super().human_force(m, d, h)
        self.before = clearance(m, d, self) if self.enabled else None
        self.normal = np.zeros(2)
        self.external = 0.0
        self.hand_normal = np.zeros(2)
        for i, c in enumerate(d.contact):
            if c.efc_address < 0 or self.geom not in c.geom:
                continue
            g = c.geom1 if c.geom2 == self.geom else c.geom2
            local = np.empty(6)
            mj.mj_contactForce(m, d, i, local)
            if not np.isfinite(local).all() or local[0] < 0:
                raise ValueError("contact force")
            if g in self.blocks:
                if not self.enabled:
                    raise ValueError("support in control")
                self.normal[self.blocks.index(g)] += local[0]
            else:
                side = hand(m, g)
                if side in ("r", "l"):
                    self.hand_normal["rl".index(side)] += local[0]
                else:
                    self.external += local[0]
        self.mcp = []
        for side in "rl":
            j = m.joint("mcp2_flexion_" + side)
            k = j.dofadr[0]
            self.mcp.extend(
                [d.qpos[j.qposadr[0]], d.qfrc_applied[k], d.qfrc_constraint[k]]
            )
        return result

    def after(self, m, d, h):
        super().after(m, d, h)
        # clearance reads current free qpos and the stationary support poses.
        rec = self.history[-1]
        rec.update(
            before_mm=self.before,
            after_mm=clearance(m, d, self) if self.enabled else None,
            support_r_N=self.normal[0],
            support_l_N=self.normal[1],
            hand_r_N=self.hand_normal[0],
            hand_l_N=self.hand_normal[1],
            other_normal_N=self.external,
            vz_m_s=d.qvel[-4],
        )
        keys = ("angle_rad", "muscle_Nm", "constraint_Nm")
        fields = [k + "_" + s for s in "rl" for k in keys]
        rec.update(zip(fields, self.mcp, strict=True))


def control(tag, omit, result):
    expected = [
        x for x in read(CONTROL, "mcp")
        if x["variant"] == tag and int(x["omit_plan"]) == int(omit)
        and float(x["dt_ms"]) == result["dt_ms"]
    ]
    if len(expected) != 1:
        raise ValueError("control identity")
    keys = ("axes", "valid_ms", "stop_ms", "peak_human_N", "last_height_delta_mm")
    same([{k: expected[0][k] for k in keys}], [{k: str(result[k]) for k in keys}])


def main(folder, lib, source, wrist, dest):
    dest.mkdir(parents=True, exist_ok=False)
    r, sp = setup(folder, lib, source, 20, station=BenchRack)
    gear = r.equipment
    eq = r.m.eq_data.copy()
    records = []
    with np.load(wrist / "wrist.npz", allow_pickle=False) as z:
        if z["allow_training"].item() is not False:
            raise ValueError("archive")
        for tag in ("index0", "index-10"):
            q = z[tag]
            for omit in (False, True):
                gear.enabled = False
                r.m.eq_data[:] = eq
                fn = prepare(r, sp, "bench", q, palms=True)
                act, force, err, _ = plan(r, fn, omit)
                for dt in (0.25, 0.125):
                    for enabled in (False, True):
                        gear.enabled = enabled
                        r.m.eq_data[:] = eq
                        rows = trial(
                            r, sp, "bench", q, dt / 1000,
                            act.copy(), force.copy(), palms=True,
                        )
                        report = summarize(rows, 20)
                        if not enabled:
                            control(tag, omit, report)
                        for x in rows:
                            x.update(
                                variant=tag, rack=int(enabled),
                                omit_plan=int(omit), fit_Nm=err,
                            )
                        records.extend(rows)
                        print(
                            tag, omit, dt, enabled,
                            report["valid_ms"], report["axes"], flush=True,
                        )
    # Publish only complete paired batches to downstream review.
    save(dest, "paired", records)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
