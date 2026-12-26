"""Private 428-channel diagnostic stepping. No policy, reward or training export."""

import sys
from pathlib import Path

import numpy as np
import opensim as os
from native_report import save
from trc_boundary import boundary
from trc_control import Drive
from trc_dynamic import Spine, run
from trc_reduced import Knee
from trc_rig import FRAMES, Rig


class Probe:
    def __init__(self, r, folder):
        self.r = r
        self.folder = folder
        self.orig = r.m.eq_data.copy()
        for _, bank in r.extra.banks:
            bank.clean_state = os.State(bank.state)
        r.read(FRAMES[0])
        self.spine = Spine(r)
        self.stream = None
        self.clock = None

    def close(self):
        if self.stream is not None:
            self.stream.close()
        self.stream = None

    def observe(self):
        d = self.r.d
        state = np.r_[d.qpos, d.qvel, self.drive.current]
        if not np.isfinite(state).all():
            raise ValueError("state")
        return state

    def reset(self, f, windows):
        self.close()
        if f not in FRAMES or type(windows) is not int or windows < 1:
            raise ValueError("episode")
        r = self.r
        r.m.eq_data[:] = self.orig
        self.drive = Drive()
        self.remaining = windows * 20
        self.stream = run(
            r,
            self.spine,
            self.folder,
            f,
            0.5,
            windows * 10,
            integrator=Knee(r, "knees"),
            drive=self.drive,
            pause=True,
            clock=self.clock,
        )
        try:
            if next(self.stream) is not None or boundary(self.spine, r.d)[0]:
                raise ValueError("initial state")
            if self.clock is not None and self.clock.invalid(r.m, r.d, 0):
                raise ValueError("clock start")
            self.names = tuple(self.drive.names)
            return self.observe()
        except Exception:
            self.close()
            raise

    def step(self, u):
        if self.stream is None:
            raise RuntimeError("reset required")
        self.drive.accept(u)
        support = 0.0
        try:
            for n in range(1, 21):
                row = next(self.stream)
                self.remaining -= 1
                support += row["support_N"] * 0.0005
                reason = row["axes"] or boundary(self.spine, self.r.d)[0]
                if self.clock is not None and self.clock.invalid(
                    self.r.m, self.r.d, row["tick"]
                ):
                    reason = reason or self.clock.reason
                if reason:
                    break
            terminal = bool(reason)
            truncated = self.remaining == 0 and not terminal
            state = self.observe()
            if terminal or truncated:
                self.close()
            return (
                state,
                terminal,
                truncated,
                {"reason": reason, "ticks": n, "support_Ns": support},
            )
        except Exception:
            self.close()
            raise


def test_session(probe):
    for f in FRAMES:
        outputs = []
        for _ in range(2):
            start = probe.reset(f, 3)
            u = start[-428:].copy()
            path = [start]
            info = []
            for command in [u, np.where(u < 0.5, 1.0, 0.0), u]:
                state, done, limit, item = probe.step(command)
                path.append(state)
                info.append(item)
                if done or limit:
                    break
            try:
                probe.step(u)
            except RuntimeError:
                pass
            else:
                raise ValueError("step after end")
            outputs.append((np.stack(path), info))
        np.testing.assert_array_equal(outputs[0][0], outputs[1][0])
        if outputs[0][1] != outputs[1][1] or done == limit:
            raise ValueError("termination")
        yield {
            "frame": f,
            "channels": len(probe.names),
            "obs": len(state),
            "elapsed_ms": sum(z["ticks"] for z in info) / 2,
            "terminated": done,
            "truncated": limit,
            "reason": item["reason"],
            "impulse_Ns": sum(z["support_Ns"] for z in info),
            "identical": True,
        }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:])
    save(
        dest,
        "session",
        list(test_session(Probe(Rig(folder, lib, source, thumb=True), path))),
    )
