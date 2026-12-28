"""CPU-only sensor and integration backend for the native full-body audit.

No network, checkpoint format, reward, sampling policy or training code is used
here. Only the native evaluator's frame layout and its existing safety stop
are reproduced. See validation.evaluate for the scalar reference.
"""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile

import mujoco as mj
import numpy as np

from motionlab.body.physics import independent


class _API(ct.Structure):
    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "step",
            "forward",
            "kinematics",
            "comPos",
            "collision",
            "contactForce",
        )
    ]


class _Slot(ct.Structure):
    _fields_ = [
        (k, ct.c_void_p)
        for k in (
            "model",
            "data",
            "ids",
            "groups",
            "origin",
            "states",
            "commands",
            "frames",
        )
    ]


@lru_cache(maxsize=1)
def binding():
    """Load the exact MuJoCo shared object used by this Python environment."""
    root = Path(mj.__file__).resolve().parent
    mac = sys.platform == "darwin"
    ext = f".{mj.__version__}.dylib" if mac else f".so.{mj.__version__}"
    runtime = ct.CDLL(str(root / ("libmujoco" + ext)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "eval.so"
        subprocess.run(
            [
                "cc",
                "-std=c11",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-dynamiclib" if mac else "-shared",
                "-I",
                str(root / "include"),
                str(Path(__file__).with_name("native_eval.c")),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    if (
        lib.header_version() != mj.mj_version()
        or runtime.mj_version() != mj.mj_version()
        or lib.frame_size() != 31 * 8
        or lib.slot_size() != ct.sizeof(_Slot)
    ):
        raise RuntimeError("MuJoCo or audit frame ABI mismatch")
    lib.advance.argtypes = [ct.c_void_p] * 9 + [ct.c_int] * 3
    lib.advance.restype = ct.c_int
    lib.advance_group.argtypes = (
        [ct.POINTER(_API), ct.POINTER(_Slot)]
        + [ct.c_int] * 3
        + [ct.c_void_p] * 3
        + [ct.c_int] * 4
    )
    lib.advance_group.restype = ct.c_int
    api = _API(
        *(ct.cast(getattr(runtime, "mj_" + n), ct.c_void_p) for n, _ in _API._fields_)
    )
    return lib, runtime, api


def _layout(m):
    if (
        m.opt.timestep != 0.002
        or m.opt.integrator != mj.mjtIntegrator.mjINT_EULER
        or m.nplugin
        or m.nflex
        or m.nmocap
        or m.nuserdata
        or m.opt.enableflags
        or m.opt.disableflags
        or mj.mj_stateSize(m, mj.mjtState.mjSTATE_FULLPHYSICS) != 1 + m.nq + m.nv + m.na
        or any(
            getattr(mj, name)() is not None
            for name in dir(mj)
            if name.startswith("get_mjcb_")
        )
    ):
        raise ValueError("Unsupported dynamics or callback; use validation.evaluate")
    feet = [m.body(n + "_" + s).id for s in "rl" for n in ("calcn", "toes")]
    legs = [
        m.joint(n + "_" + s).qposadr[0]
        for s in "rl"
        for n in ("hip_flexion", "knee_angle", "ankle_angle")
    ]
    ids = np.array(
        [
            m.geom("floor").id,
            m.body("head").id,
            *feet,
            *legs,
            m.joint("flex_extension").qposadr[0],
        ],
        dtype=np.int32,
    )
    group = np.full(m.njnt, -1, dtype=np.int32)
    limited = m.jnt_limited.astype(bool)
    group[limited & (m.jnt_type == mj.mjtJoint.mjJNT_HINGE)] = 1
    group[limited & (m.jnt_type == mj.mjtJoint.mjJNT_SLIDE)] = 2
    group[independent(m)] = 0
    return ids, group


@dataclass(frozen=True)
class Body:
    """Compiled topology and immutable joint/sensor indices shared by lanes."""

    model: object
    ids: np.ndarray
    groups: np.ndarray

    @classmethod
    def from_model(cls, m):
        return cls(m, *_layout(m))


class Lane:
    """An independent no-reset rollout with a fresh mjData and controller history."""

    def __init__(self, body, initial, period, full_forward=False):
        m = body.model
        self.m = m
        self.d = d = mj.MjData(m)
        self.period = period
        self.full_forward = bool(full_forward)
        self.tick = 0
        self.done = False
        self.states = np.empty((period + 1, m.nq + m.nv + m.na))
        self.frames = np.empty((period, 31))
        self.commands = np.empty((period, m.nu))
        mj.mj_setState(m, d, np.r_[0.0, initial], mj.mjtState.mjSTATE_FULLPHYSICS)
        mj.mj_forward(m, d)
        self.states[0] = initial
        self.origin = np.r_[d.subtree_com[1], d.xpos[body.ids[2:6], :2].ravel()]
        lib, self._runtime, self._api = binding()
        self._body = body
        self._advance = lib.advance
        self._args = (
            ct.byref(self._api),
            m._address,
            d._address,
            body.ids.ctypes.data,
            body.groups.ctypes.data,
            self.origin.ctypes.data,
        )
        self._buffers = (self.states.ctypes.data, self.frames.ctypes.data)

    @property
    def state(self):
        return self.states[self.tick]

    def advance(self, command, block):
        n = min(block, self.period - self.tick)
        if self.done or n <= 0 or np.shape(command) != (self.m.nu,):
            raise ValueError("Invalid decision or retired lane")
        u = np.ascontiguousarray(command, dtype=np.float64)
        end = self._advance(
            *self._args, u.ctypes.data, *self._buffers, self.tick, n, self.full_forward
        )
        if end < 0:
            raise FloatingPointError(
                f"Native physics or command error {end} at tick {self.tick}"
            )
        last = end or self.tick + n
        self.commands[self.tick : last] = u
        self.tick = last
        self.done = end != 0 or last == self.period

    def trial(self):
        if not self.done:
            raise RuntimeError("Incomplete native trial")
        t = self.tick
        f = self.frames[:t]
        states = self.states[: t + 1]
        if not np.isfinite(f).all() or not np.isfinite(states).all():
            raise FloatingPointError("Nonfinite physics or readout")
        return dict(
            states=states,
            u=self.commands[:t],
            metrics=f[:, :7],
            joints=f[:, 7:13],
            excess_deg=f[:, 13],
            coupled_deg=f[:, 14],
            coupled_mm=f[:, 15],
            loads=f[:, 16:].reshape(t, 5, 3),
            period=self.period,
        )


class LaneGroup:
    """One FFI call per decision, including a packed observation for the next call."""

    def __init__(self, lanes, block):
        self.lanes = lanes
        first = lanes[0]
        self.period, self.full = first.period, first.full_forward
        self.observations = np.stack([lane.state for lane in lanes])
        self.ended = np.zeros(len(lanes), dtype=np.int32)
        self.block, self.tick = block, 0
        self.shape = (len(lanes), first.m.nu)
        if block <= 0 or any(
            lane.tick
            or lane.done
            or lane.period != self.period
            or lane.full_forward != self.full
            or lane.m.nu != first.m.nu
            for lane in lanes
        ):
            raise ValueError("Need a compatible fresh group")
        slots = (_Slot * len(lanes))()
        for slot, lane in zip(slots, lanes, strict=True):
            b = lane._body
            slot.model, slot.data = lane.m._address, lane.d._address
            slot.ids, slot.groups = b.ids.ctypes.data, b.groups.ctypes.data
            slot.origin, slot.states = lane.origin.ctypes.data, lane.states.ctypes.data
            slot.commands, slot.frames = (
                lane.commands.ctypes.data,
                lane.frames.ctypes.data,
            )
        lib, self.runtime, api = binding()
        self._advance = lib.advance_group
        self._args = (ct.byref(api), slots, *self.shape, self.observations.shape[1])

    def advance(self, commands):
        if self.tick >= self.period or np.shape(commands) != self.shape:
            raise ValueError("Invalid or finished group")
        u = np.ascontiguousarray(commands, dtype=np.float64)
        n = min(self.block, self.period - self.tick)
        active = self._advance(
            *self._args,
            u.ctypes.data,
            self.observations.ctypes.data,
            self.ended.ctypes.data,
            self.period,
            self.tick,
            n,
            self.full,
        )
        if active < 0:
            raise FloatingPointError(f"Native batch error {active} at tick {self.tick}")
        self.tick += n
        if not active:
            self.tick = self.period
            for lane, stop in zip(self.lanes, self.ended, strict=True):
                lane.tick, lane.done = int(stop), True
        return active
