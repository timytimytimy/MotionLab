"""Run independent MuJoCo environments in native threads with per-substep loads."""

import ctypes as ct
import functools
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from motionlab.body.anatomy import FEET


class _Physics(ct.Structure):
    """Match Physics from native_batch.c. Keep the owning CDLL alive as well."""

    _fields_ = [
        (name, ct.c_void_p)
        for name in (
            "step",
            "forward",
            "contactForce",
            "kinematics",
            "comPos",
            "comVel",
            "subtreeVel",
            "copyData",
        )
    ]


@functools.lru_cache(maxsize=1)
def _library():
    root = Path(mj.__file__).parent
    source = Path(__file__).with_suffix(".c")
    mac = sys.platform == "darwin"
    suffix = f".{mj.__version__}.dylib" if mac else f".so.{mj.__version__}"
    engine = ct.CDLL(str(root / ("libmujoco" + suffix)))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "batch.so"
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
                str(source),
                "-o",
                str(path),
            ],
            check=True,
        )
        lib = ct.CDLL(str(path))
    if (
        lib.header_version() != mj.mj_version()
        or engine.mj_version() != mj.mj_version()
    ):
        raise RuntimeError("MuJoCo header / runtime mismatch")
    ptr, integer = ct.c_void_p, ct.c_int
    lib.integrate.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        integer,
        ptr,
        ptr,
        integer,
        integer,
        ptr,
        integer,
        ptr,
        ptr,
        ptr,
    ]
    lib.integrate.restype = integer
    lib.ml_window.argtypes = [
        ptr,
        ptr,
        ptr,
        ptr,
        ptr,
        integer,
        ptr,
        integer,
        ptr,
        integer,
        ptr,
        integer,
        ptr,
        integer,
        ptr,
        integer,
        integer,
        ptr,
    ]
    lib.ml_window.restype = integer
    api = _Physics(
        *[ct.cast(getattr(engine, "mj_" + name), ptr) for name, _ in _Physics._fields_]
    )
    return lib, engine, api


class NativeBatch:
    """One immutable model and exclusive mjData per lane. Models can repeat."""

    def __init__(
        self, m, ds, threads, *, clearance_ids=(), models=None, trace_limits=False
    ):
        self.m, self.ds = m, tuple(ds)
        n = len(self.ds)
        if not n or threads <= 0 or len({d._address for d in self.ds}) != n:
            raise ValueError("Use positive threads and distinct data for each lane")
        self.models = (m,) * n if models is None else tuple(models)
        if len(self.models) != n or any(
            d.model is not model or model.opt.timestep != 0.002
            for d, model in zip(self.ds, self.models, strict=True)
        ):
            raise ValueError("Expected data from this model at 2 ms physics steps")
        for model in {id(a): a for a in self.models}.values():
            if model is not m and (
                (model.nu, model.nbody, model.njnt) != (m.nu, m.nbody, m.njnt)
                or model.geom("floor").id != m.geom("floor").id
                or any(model.body(k).id != m.body(k).id for k in FEET)
                or not np.array_equal(model.jnt_limited, m.jnt_limited)
            ):
                raise ValueError(
                    "Contact groups or joint layout differ across subjects"
                )
        self.model_ptrs = (ct.c_void_p * n)(*[model._address for model in self.models])
        self.lib, self.engine, self.api = _library()
        self._lock = threading.Lock()
        self.ptrs = (ct.c_void_p * n)(*[d._address for d in self.ds])
        self.groups = np.full(m.nbody, 2, dtype=np.int32)
        for i, name in enumerate(FEET):
            self.groups[m.body(name).id] = i // 2
        self.floor = m.geom("floor").id
        ids = np.asarray(clearance_ids)
        if ids.ndim != 1 or (
            ids.size
            and (
                ids.dtype.kind not in "iu"
                or ids.min() < 0
                or ids.max() >= m.njnt
                or not m.jnt_limited[ids].all()
            )
        ):
            raise ValueError("Expected valid limited joint indices")
        self.clearance_ids = ids.astype(np.int32, order="C", copy=True)
        self.margin = np.full(n, np.inf)
        self.joint_trace = (
            np.empty((n, 5, len(self.clearance_ids))) if trace_limits else None
        )
        self.threads = min(threads, n)
        self.pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        self.parts = [
            (i * n // self.threads, (i + 1) * n // self.threads)
            for i in range(self.threads)
        ]

    def integrate(self, commands, *, active=None):
        with self._lock:
            return self._integrate(commands, active)

    def _integrate(self, commands, active):
        n = len(self.ds)
        parts, indices = self.parts, None
        if active is not None:
            if active.shape != (n,) or active.dtype != np.bool_:
                raise ValueError("Expected one boolean per physical lane")
            indices = np.flatnonzero(active).astype(np.int32)
            size = len(indices)
            parts = [(a * size // n, b * size // n) for a, b in self.parts]
        u = np.ascontiguousarray(commands, dtype=np.float64)
        if u.shape != (n, self.m.nu) or not np.isfinite(u).all():
            raise ValueError("Invalid controls")
        loads = np.zeros((n, 5, 3))
        args = (
            ct.byref(self.api),
            self.model_ptrs,
            self.ptrs,
            self.groups.ctypes.data,
            self.floor,
        )

        # CDLL releases the GIL. The closure keeps both buffers and the mjData
        # instances alive even if a KeyboardInterrupt unwinds the caller.
        def run(part):
            return self.lib.integrate(
                *args,
                u.ctypes.data,
                loads.ctypes.data,
                *part,
                self.clearance_ids.ctypes.data,
                len(self.clearance_ids),
                self.margin.ctypes.data,
                self.joint_trace.ctypes.data if self.joint_trace is not None else None,
                indices.ctypes.data if indices is not None else None,
            )

        if self.pool is None:
            codes = [run(parts[0])]
        else:
            codes = list(self.pool.map(run, parts))
        for i in codes:
            if i >= 0:
                d = self.ds[i]
                warnings = [
                    (mj.mjtWarning(j).name, int(w.lastinfo))
                    for j, w in enumerate(d.warning)
                    if w.number
                ]
                raise RuntimeError(
                    f"invalid physical transition, stopping batch: slot={i}, next_time={d.time:.4f}, warnings={warnings}"
                )
        return loads

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()


class Window:
    """Continuous double-precision integration for branch search and sensor collection.

    The destination batch owns scratch mjData. Source states, including all
    solver history, are copied only once at the fork. The caller exclusively
    owns the source until return. All 2 ms loads/margins are available.
    """

    def __init__(self, batch, q, v, bodies, *, root=1):
        m = batch.m
        self.batch = batch
        for ids, bound in ((q, m.nq), (v, m.nv), (bodies, m.nbody), ([root], m.nbody)):
            x = np.asarray(ids)
            if x.ndim != 1 or (
                x.size and (x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= bound)
            ):
                raise ValueError("Invalid observation indices")
        if any(
            (x.nq, x.nv, x.na) != (m.nq, m.nv, m.na)
            or x.nplugin
            or x.nflex
            or x.opt.integrator != mj.mjtIntegrator.mjINT_EULER
            or x.opt.enableflags
            or x.opt.disableflags
            for x in batch.models
        ) or any(
            getattr(mj, n)() is not None for n in dir(mj) if n.startswith("get_mjcb_")
        ):
            raise ValueError("Need compatible Euler models without callbacks")
        self.layout = np.array(
            [len(q), len(v), len(bodies), root, *q, *v, *bodies], dtype=np.int32
        )
        self.stride = len(q) + len(v) + 6 + 3 * len(bodies) + 16

    def collect(self, commands, ticks, *, active=None, sources=None):
        b = self.batch
        n = len(b.ds)
        ctrl = np.ascontiguousarray(commands, dtype=np.float64)
        ticks = np.asarray(ticks)
        if (
            ticks.ndim != 1
            or not ticks.size
            or ticks.dtype.kind not in "iu"
            or ticks.min() < 1
            or ticks.max() > 10000
            or ctrl.shape != (len(ticks), n, b.m.nu)
            or not np.isfinite(ctrl).all()
            or ctrl.min() < 0
            or ctrl.max() > 1
        ):
            raise ValueError("Invalid excitation sequence or hold times")
        if active is None:
            active = np.ones(n, dtype=bool)
        if active.dtype != np.bool_ or active.shape != (n,):
            raise ValueError("One active flag per lane required")
        indices = np.flatnonzero(active).astype(np.int32)
        schedule = np.repeat(
            np.arange(len(ticks), dtype=np.int32), ticks.astype(np.int64)
        )
        rows = np.zeros((n, len(schedule), self.stride), dtype=np.float64)
        src = None
        if sources is not None:
            sources = tuple(sources)
            occupied = {d._address for d in b.ds}
            if len(sources) != n or any(
                d.model is not m or d._address in occupied
                for m, d in zip(b.models, sources, strict=True)
            ):
                raise ValueError(
                    "Source must be independent and match each exact model"
                )
            src = (ct.c_void_p * n)(*[d._address for d in sources])
        if len(indices):
            k = min(b.threads, len(indices))

            def run(j):
                return b.lib.ml_window(
                    ct.byref(b.api),
                    b.model_ptrs,
                    b.ptrs,
                    src,
                    b.groups.ctypes.data,
                    b.floor,
                    b.clearance_ids.ctypes.data,
                    len(b.clearance_ids),
                    self.layout.ctypes.data,
                    self.stride,
                    ctrl.ctypes.data,
                    n,
                    schedule.ctypes.data,
                    len(schedule),
                    indices.ctypes.data,
                    j * len(indices) // k,
                    (j + 1) * len(indices) // k,
                    rows.ctypes.data,
                )

            with b._lock:
                results = list(b.pool.map(run, range(k))) if k > 1 else [run(0)]
            if max(results) >= 0 or not np.isfinite(rows[:, :, :-1]).all():
                raise FloatingPointError(
                    f"Invalid integration in window, slot={max(results)}"
                )
        return rows
