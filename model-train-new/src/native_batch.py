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

from data import FEET


class _Physics(ct.Structure):
    """Match Physics from native_batch.c. Keep the owning CDLL alive as well."""

    _fields_ = [(name, ct.c_void_p) for name in ("step", "forward", "contactForce")]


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
    ]
    lib.integrate.restype = integer
    api = _Physics(
        *[ct.cast(getattr(engine, "mj_" + name), ptr) for name, _ in _Physics._fields_]
    )
    return lib, engine, api


class NativeBatch:
    """Share a read-only model, partitioning exclusive mjData instances by lane."""

    def __init__(self, m, ds, threads, *, clearance_ids=()):
        self.m, self.ds = m, tuple(ds)
        n = len(self.ds)
        if not n or threads <= 0 or len({d._address for d in self.ds}) != n:
            raise ValueError("Use positive threads and distinct data for each lane")
        if any(d.model is not m for d in self.ds) or m.opt.timestep != 0.002:
            raise ValueError("Expected data from this model at 2 ms physics steps")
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
        self.threads = min(threads, n)
        self.pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None
        self.parts = [
            (i * n // self.threads, (i + 1) * n // self.threads)
            for i in range(self.threads)
        ]

    def integrate(self, commands):
        with self._lock:
            return self._integrate(commands)

    def _integrate(self, commands):
        n = len(self.ds)
        u = np.ascontiguousarray(commands, dtype=np.float64)
        if u.shape != (n, self.m.nu) or not np.isfinite(u).all():
            raise ValueError("Invalid controls")
        loads = np.zeros((n, 5, 3))
        args = (
            ct.byref(self.api),
            self.m._address,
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
            )

        if self.pool is None:
            codes = [run((0, n))]
        else:
            codes = list(self.pool.map(run, self.parts))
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
