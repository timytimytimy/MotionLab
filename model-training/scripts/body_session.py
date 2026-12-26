"""Stateful CPU instrument for causal controls. No reference or task reward."""

import numpy as np
from combined_drive import Combined
from joint_start import Joint
from native_contact import integrate
from shoulder_seed import Transfer
from support_clock import Clock


class Live:
    def __init__(self, joint, windows, method):
        self.method = method
        self.joint = joint
        self.windows = windows

    def bind(self, m, ids, names, initial, h, ticks):
        self.names = tuple(names) + tuple(self.joint.forces)
        self.drive = Combined(
            self.joint, self.names, np.zeros((self.windows, len(self.names))), 0.01
        )
        self.subcycles = 2 if self.method in ("split", "left_half") else 1
        self.drive.bind(
            m, ids, names, initial, h / self.subcycles, ticks * self.subcycles
        )
        self.repeat = self.drive.base.repeat // self.subcycles

    def accept(self, u):
        self.u = u

    def begin(self, k, act):
        if self.method == "split":
            return self.drive.advance(2 * k, act, command=self.u, method="rk4")
        return act

    def advance(self, k, act):
        if self.subcycles == 2:
            if self.method == "left_half":
                act = self.drive.advance(2 * k, act, command=self.u, method="rk4")
            return self.drive.advance(2 * k + 1, act, command=self.u, method="rk4")
        return self.drive.advance(k, act, command=self.u, method=self.method)


class Session:
    def __init__(
        self,
        folder,
        lib,
        ms,
        windows,
        *,
        method="euler",
        squat=False,
        fiber_start="legacy",
        include_levator=False,
        lumbar_image=False,
        knee_deg=0,
        reuse=False,
        physical_frames=False,
        end_on_contact=False,
        full_domain=False,
        reduced_knees=False,
    ):
        if method not in ("euler", "rk4", "split", "left_half"):
            raise ValueError("integrator")
        self.method = method
        if type(windows) is not int or windows <= 0 or ms not in (0.25, 0.5, 1):
            raise ValueError("clock")
        if type(squat) is not bool:
            raise ValueError("squat mode")
        if fiber_start not in ("legacy", "static", "final"):
            raise ValueError("fiber initialization")
        self.fiber_start = fiber_start
        if type(include_levator) is not bool:
            raise ValueError("shoulder layout")
        self.include_levator = include_levator
        if type(lumbar_image) is not bool or (lumbar_image and not squat):
            raise ValueError("lumbar image requires squat domain monitor")
        self.lumbar_image = lumbar_image
        if type(full_domain) is not bool or (full_domain and not squat):
            raise ValueError("joint range checks require squat clock")
        if type(reduced_knees) is not bool or (reduced_knees and not full_domain):
            raise ValueError("reduced knees require range monitoring")
        self.reduced_knees = reduced_knees
        self.full_domain = full_domain
        self.squat = squat
        if (reuse or knee_deg) and not squat:
            raise ValueError("squat only")
        self.end_on_contact = end_on_contact
        self.physical_frames = physical_frames
        self.seed_deg = knee_deg
        self.cache = {} if reuse else None
        self.args = folder, lib, ms, windows
        self.run = None

    def close(self):
        if self.run is not None:
            self.run.close()
            self.run = None

    def checkpoint(self):
        from body_checkpoint import snapshot

        if self.run is None or not self.squat:
            raise RuntimeError("active squat session required")
        return snapshot(self.live, self.clock)

    def initial_pose(self, folder):
        if self.seed_deg:
            from knee_native import stance_seed

            return stance_seed(folder, self.seed_deg, max_nfev=500, neutral=True)
        return Transfer(folder, chart="source")

    def reset(self, *, snapshot=None):
        self.close()
        folder, lib, ms, windows = self.args
        j = self.cache["joint"] if self.cache else Joint(folder)
        j.include_levator = self.include_levator
        if self.squat:
            from squat_clock import SquatClock

            self.clock = SquatClock(folder)
            self.clock.end_on_contact = self.end_on_contact
            self.clock.full_domain = self.full_domain
        else:
            self.clock = Clock()
        self.live = Live(j, windows, self.method)
        self.live.library = lib
        self.live.reduced_knees = self.reduced_knees
        self.live.lumbar_image = self.lumbar_image
        self.live.fiber_start = self.fiber_start
        if snapshot is not None and not self.squat:
            raise ValueError("squat only")
        self.live.resume = snapshot
        seed = None if self.cache else self.initial_pose(folder)
        self.live.physical_frames = self.physical_frames
        self.live.reset_cache = self.cache
        self.run = integrate(
            folder,
            lib,
            ms,
            "elliptic",
            windows * 10,
            j,
            joint_start=True,
            initial_pose=seed,
            preserve_chart=True,
            before_step=self.clock.before,
            observer=self.clock.after,
            excitation=self.live,
            interactive=True,
            task_monitor=self.clock if self.squat else None,
        )
        obs, stop, _, info = self._receive(None)
        if stop:
            raise RuntimeError(info.get("invalid_reason", "reset"))
        return obs

    def _receive(self, u):
        try:
            k, d, stop, end = self.run.send(u)
            self.names = self.live.names
            act = self.live.drive.history[-1]
            if (
                not np.isfinite(np.r_[d.qpos, d.qvel, act]).all()
                or self.clock.steps != k
            ):
                raise RuntimeError("invalid physical state")
            obs = {
                "qpos": d.qpos.copy(),
                "qvel": d.qvel.copy(),
                "activation": act.copy(),
            }
            rows = (
                ()
                if not k or stop
                else tuple(
                    dict(r) for r in self.clock.finish(k // self.live.repeat)[-2:]
                )
            )
            info = {"substep": k, "time_s": float(d.time), "support": rows}
            if self.squat:
                info.update(self.clock.report(stop))
            if stop or end:
                self.close()
            return (
                obs,
                bool(stop),
                bool(end and not stop),
                info,
            )
        except BaseException:
            self.close()
            raise

    def step(self, action):
        if self.run is None:
            raise RuntimeError("reset required")
        u = np.array(action, dtype=float, copy=True)
        if u.shape != (len(self.names),) or not np.all((0 <= u) & (u <= 1)):
            raise ValueError("invalid excitation")
        return self._receive(u)
