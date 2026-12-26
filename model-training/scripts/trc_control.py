"""Excitation port for off-policy physics checks only. No trajectory input."""

import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from native_report import save
from trc_dynamic import Spine, run
from trc_reduced import Knee
from trc_rig import FRAMES, Rig


class Drive:
    def bind(self, r, spine, initial):
        self.current = initial.copy()
        self.command = self.current.copy()
        self.parts = []
        for ix, bank in r.extra.banks:
            self.parts.append(
                (358 + ix, bank.model, bank.state, [a for _, a, _ in bank.parts])
            )
        self.parts.append((np.arange(380, 420), spine.o, spine.s, spine.muscles))
        self.ix = np.r_[0:358, 420:428]
        self.params = np.vstack(
            [
                r.m.actuator_dynprm[r.ids, :3],
                np.tile(r.thumb.ref.actuator_dynprm[:, :3], (2, 1)),
            ]
        )
        for model, idx in [(r.m, r.ids), (r.thumb.ref, np.arange(4))]:
            if np.any(model.actuator_dyntype[idx] != mj.mjtDyn.mjDYN_MUSCLE):
                raise ValueError("dynamics")
        self.names = (
            [r.m.actuator(i).name for i in r.ids]
            + list(r.extra.forces)
            + [a.getName() for a in spine.muscles]
            + r.thumb.names
        )
        if len(set(self.names)) != 428 or len(self.names) != 428:
            raise ValueError("layout")
        for ix, _, s, mus in self.parts:
            np.testing.assert_allclose(
                [a.getActivation(s) for a in mus], initial[ix], rtol=0, atol=1e-8
            )

    def accept(self, u):
        u = np.asarray(u, dtype=float)
        if u.shape != (428,) or not np.all((u >= 0) & (u <= 1)):
            raise ValueError("excitation")
        self.command = u.copy()

    def advance(self, h):
        u = self.command
        new = self.current.copy()
        new[self.ix] += h * np.array(
            [
                mj.mju_muscleDynamics(x, y, p)
                for x, y, p in zip(
                    u[self.ix], self.current[self.ix], self.params, strict=True
                )
            ]
        )
        for ix, m, s, mus in self.parts:
            controls = m.getControls(s)
            for a, x in zip(mus, u[ix], strict=True):
                a.setControls(os.Vector(1, float(x)), controls)
            m.setControls(s, controls)
            m.computeStateVariableDerivatives(s)
            np.testing.assert_allclose(
                [a.getExcitation(s) for a in mus], u[ix], atol=1e-10, rtol=0
            )
            rates = [a.getStateVariableDerivativeValue(s, "activation") for a in mus]
            for i, a, rate in zip(ix, mus, rates, strict=True):
                val = a.getActivation(s) + h * rate
                a.setActivation(s, val)
                new[i] = a.getActivation(s)
        if not np.all((new >= 0) & (new <= 1)):
            raise ValueError("activation")
        self.current = new


def exercise(r, folder, f, spine, pattern):
    drive = Drive()
    engine = Knee(r, "knees")
    stream = run(r, spine, folder, f, 0.5, 30, integrator=engine, drive=drive)
    for k, row in enumerate(stream):
        if k == 0:
            initial = drive.current.copy()
            command = np.where(initial < 0.5, 1.0, 0.0)
        if k == 19 and pattern == "pulse":
            drive.accept(command)
        if k == 39:
            drive.accept(initial)
        if k in (19, 39, 59):
            delta = drive.current - initial
            yield row, delta, r.d.qpos.copy(), r.d.qvel.copy()


def probe(r, folder):
    for _, bank in r.extra.banks:
        bank.clean_state = os.State(bank.state)
    r.read(FRAMES[0])
    spine = Spine(r)
    original = r.m.eq_data.copy()
    for f in FRAMES:
        trials = []
        for pattern in ["hold", "pulse", "pulse"]:
            r.m.eq_data[:] = original
            trials.append(list(exercise(r, folder, f, spine, pattern)))
        for (base, _, q, v), (row, delta, x, w), (rep, z, y, t) in zip(
            *trials, strict=True
        ):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(w, t)
            np.testing.assert_array_equal(delta, z)
            if row != rep:
                raise ValueError("replay")
            if row["tick"] == 40 and (min(abs(delta)) < 1e-8 or np.array_equal(v, w)):
                raise ValueError("unresponsive")
            yield {
                "frame": f,
                "ms": row["tick"] * 0.5,
                "channels_changed": np.count_nonzero(abs(delta) > 1e-8),
                "max_activation_change": max(abs(delta)),
                "peak_qpos_change": max(abs(x - q)),
                "peak_qvel_change": max(abs(w - v)),
                "root_delta_mm": row["root_mm"] - base["root_mm"],
                "support_delta_N": row["support_N"] - base["support_N"],
                "outside": row["outside"],
                "identical_replay": True,
            }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:])
    save(dest, "pulse", list(probe(Rig(folder, lib, source, thumb=True), path)))
