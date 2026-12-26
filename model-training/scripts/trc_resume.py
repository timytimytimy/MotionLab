"""Recover hidden tissue states by deterministic re-execution. Private diagnostic only."""

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from body_checkpoint import checksum
from native_report import save
from squat_clock import SquatClock
from squat_transition import Stream
from trc_equipment import Shaft
from trc_rig import FRAMES, Rig
from trc_session import Probe


class Stepping(Probe):
    def reset(self, f, windows):
        self.clock = SquatClock(self.r.folder)
        initial = super().reset(f, windows)
        self.commands = []
        self.frame = f
        self.windows = windows
        self.first = initial.copy()
        return initial

    def step(self, u):
        x, stop, end, info = super().step(u)
        self.commands.append(np.asarray(u, dtype=float).tolist())
        info.update(self.clock.report(stop))
        if stop:
            info["invalid_reason"] = info["reason"]
        else:
            info.update(
                support=self.clock.rows[-2:],
                substep=self.clock.steps,
                time_s=self.r.d.time,
            )
            if self.r.equipment:
                segment = self.r.equipment.history[-20:]
                info["equipment"] = tuple(dict(r) for r in segment)
        return x, stop, end, info

    def checkpoint(self):
        if self.stream is None:
            raise RuntimeError("closed")
        m = self.r.m
        h = hashlib.sha256()
        for a in [
            self.orig,
            m.body_mass,
            m.body_inertia,
            m.geom_contype,
            m.geom_conaffinity,
            m.geom_size,
            m.geom_margin,
            m.geom_friction,
            m.geom_solref,
            m.geom_solimp,
            m.jnt_range,
            m.jnt_axis,
            m.actuator_gainprm,
            m.actuator_dynprm,
        ]:
            h.update(a.tobytes())
        for name in (
            "lumbar.osim",
            "mob7.osim",
            "shoulder.osim",
            "ms-muscle.xml",
            "M416C-SRC/case.bin",
        ):
            with (self.r.folder / name).open("rb") as fp:
                h.update(hashlib.file_digest(fp, "sha256").digest())
        record = {
            "version": 1,
            "frame": self.frame,
            "windows": self.windows,
            "commands": list(self.commands),
            "fingerprint": h.hexdigest(),
            "engines": [mj.__version__, os.GetVersion()],
            "channels": list(self.names),
            "start": self.first.tolist(),
            "state": self.observe().tolist(),
        }
        return {"record": record, "checksum": checksum(record)}

    def restore(self, snap):
        self.close()
        try:
            data = snap["record"]
            if (
                checksum(data) != snap["checksum"]
                or len(data["commands"]) >= data["windows"]
            ):
                raise ValueError("invalid checkpoint")
            self.reset(data["frame"], data["windows"])
            for action in data["commands"]:
                _, stop, end, _ = self.step(action)
                if stop or end:
                    raise ValueError("early end")
            if self.checkpoint()["checksum"] != snap["checksum"]:
                raise ValueError("replay mismatch")
            return self.observe()
        except Exception:
            self.close()
            raise


class Task:
    """Bind an independently calibrated reviewer. Never synthesize missing labels."""

    def __init__(self, session, spec, rules, reviewer):
        if not callable(reviewer) or (spec.bar_m_s is None) != (
            session.r.equipment is None
        ):
            raise ValueError("reviewer or equipment")
        self.session = session
        self.spec = spec
        self.rules = rules
        self.reviewer = reviewer
        self.stream = None

    def reset(self, f, windows):
        self.events = []
        self.stream = Stream(self.spec, self.rules, 0.5)
        return self.session.reset(f, windows)

    def checkpoint(self):
        if self.stream is None or self.stream.closed:
            raise RuntimeError("no open task")
        physics = self.session.checkpoint()
        if self.stream.tick != len(
            physics["record"]["commands"]
        ) or self.stream.tick != len(self.events):
            raise ValueError("task boundary")
        record = {
            "version": 1,
            "physics": physics,
            "spec": asdict(self.spec),
            "rules": asdict(self.rules),
            "events": list(self.events),
            "phi": self.stream.phi,
            "judge": vars(self.stream.judge).copy(),
        }
        record["judge"].pop("spec")
        return {"record": record, "checksum": checksum(record)}

    def restore(self, snapshot):
        """Re-evaluate pure reviewers during replay, including waiting and start commands."""
        self.session.close()
        self.stream = None
        try:
            data = snapshot["record"]
            rig = data["physics"]["record"]
            if (
                snapshot["checksum"] != checksum(data)
                or data["spec"] != asdict(self.spec)
                or data["rules"] != asdict(self.rules)
                or len(rig["commands"]) >= rig["windows"]
            ):
                raise ValueError("configuration")
            x = self.reset(rig["frame"], rig["windows"])
            for u, expected in zip(rig["commands"], data["events"], strict=True):
                x, event, _ = self.step(np.asarray(u), command=expected["command"])
                if event.terminated or event.truncated or self.events[-1] != expected:
                    raise ValueError("review mismatch")
            if self.checkpoint()["checksum"] != snapshot["checksum"]:
                raise ValueError("task mismatch")
            return x
        except Exception:
            self.session.close()
            self.stream = None
            raise

    def step(self, u, command=False):
        from copy import deepcopy

        try:
            if type(command) is not bool or self.stream is None or self.stream.closed:
                raise ValueError("command or boundary")
            x, stop, end, info = self.session.step(u)
            review = None if stop else self.reviewer(x.copy(), deepcopy(info))
            event = self.stream.step(info, review, command=command, stop=stop, end=end)
            self.events.append(
                {
                    "command": command,
                    "review": checksum(asdict(review)) if not stop else None,
                    "event": asdict(event),
                }
            )
            if event.terminated or event.truncated:
                self.session.close()
            return x, event, info
        except Exception:
            self.session.close()
            raise


def check(session):
    for f in FRAMES:
        x = session.reset(f, 4)
        hold = x[-428:]
        session.step(hold)
        snapshot = json.loads(json.dumps(session.checkpoint(), allow_nan=False))
        first = [session.step(u) for u in [hold, 1 - hold, hold]]
        session.restore(snapshot)
        second = [session.step(u) for u in [hold, 1 - hold, hold]]
        for a, b in zip(first, second, strict=True):
            np.testing.assert_array_equal(a[0], b[0])
            if a[1:] != b[1:]:
                raise ValueError("replay")
        yield {
            "frame": f,
            "restore_ms": 10,
            "replayed_windows": len(first),
            "identical": True,
            "terminal": first[-1][1],
            "truncated": first[-1][2],
            "reason": first[-1][-1]["reason"],
        }


if __name__ == "__main__":
    folder, lib, source, path, dest = map(Path, sys.argv[1:6])
    save(
        dest,
        "replay",
        list(
            check(
                Stepping(
                    Rig(
                        folder,
                        lib,
                        source,
                        thumb=True,
                        equipment=Shaft(20, blades="--thorax-only" not in sys.argv),
                    ),
                    path,
                )
            )
        ),
    )
