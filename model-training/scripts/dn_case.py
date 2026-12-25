"""Invoke the upstream muscle_path and muscle_row templates on the published M416C-SRC tables."""

import ctypes as ct
import json
from pathlib import Path

import numpy as np
from path_inventory import DNS, digest
from scipy.spatial.transform import Rotation

TABLES = """site_off row_off row_dof jent_off jent_body jent_mask jent_slot site_body site_off3 site_moving site_cdof_q site_slot site_coef body_jtype body_jaxis body_cpl_qadr body_cpl_coef slot_parent slot_kjt slot_qadr slot_pos slot_quat""".split()
META = "effe459a7263a4577e3ec5de5e21dbcb5572f52a544b3cfc694f6bf9d901d233"
BIN = "7dee426da2b31e42e4d784ba29bc9c9eb862f003ed15c0be1b9e6ea34455504f"


def load(folder):
    folder = Path(folder)
    path = folder / "M416.dnmodel"
    meta = folder / "M416C-SRC/case.json"
    data = meta.with_suffix(".bin")
    for f, h in [(path, DNS), (meta, META), (data, BIN)]:
        if digest(f) != h:
            raise ValueError(f)
    raw = data.read_bytes()
    model = json.loads(path.read_text())
    t = {
        x["name"]: np.frombuffer(
            raw, x["dtype"], int(np.prod(x["shape"])), x["offset"]
        ).reshape(x["shape"])
        for x in json.loads(meta.read_text())["arrays"]
    }
    ms = model["muscles"]
    np.testing.assert_array_equal(np.diff(t["site_off"]), [len(x["path"]) for x in ms])
    np.testing.assert_allclose(t["fmax"], [x["max_isometric_force"] for x in ms])
    if not all(t["slot_parent"] < np.arange(264)):
        raise ValueError("order")
    return model, t


class Case:
    def __init__(self, folder, library):
        model, t = load(folder)
        self.model = model
        self.t = t
        self.names = [x["name"] for x in model["muscles"]]
        lib = ct.CDLL(str(Path(library).resolve()))
        self.vector = getattr(lib, "fiber_vector", None)
        if self.vector is not None:
            self.vector.argtypes = [ct.c_void_p] * 4 + [ct.c_double] + [ct.c_void_p] * 3
            self.vector.restype = None
        self.fn = lib.evaluate
        self.fiber = lib.fiber
        self.fiber.argtypes = [ct.c_void_p] * 3 + [ct.c_double] * 2 + [ct.c_void_p] * 3
        self.fiber.restype = None
        ft = "fmax lopt lslack vmax beta rigid mset pen_h lce_min pfl_a pfl_b pfl_curve mc_i mc_f mc_knot mc_sinmax".split()
        self.ft = (ct.c_void_p * len(ft))(*(t[n].ctypes.data for n in ft))
        self.fn.argtypes = [ct.c_void_p] * 4
        self.fn.restype = None
        self.buffers = (ct.c_void_p * len(TABLES))(*(t[n].ctypes.data for n in TABLES))
        self.joints = [
            b
            for b in model["bodies"]
            if b["joint"] == "revolute" and "coupled" not in b
        ]
        self.scale = {
            x["joint_name"]: x["coupled"]["coef"][1]
            for x in model["bodies"]
            if "coupled" in x
        }

    def eval(self, q):
        q = np.ascontiguousarray(q, dtype=np.float64)
        if q.shape != (80,) or not np.isfinite(q).all():
            raise ValueError("invalid pose")
        L = np.empty(416)
        R = np.zeros((416, 77))
        self.fn(self.buffers, q.ctypes.data, L.ctypes.data, R.ctypes.data)
        if not (np.all(L > 0) and np.isfinite(L).all() and np.isfinite(R).all()):
            raise ValueError("nonfinite")
        return L, R

    def pose(self, m, d):
        q = np.zeros(80)
        q[3] = 1
        for b in self.joints:
            name = b["joint_name"]
            q[b["qadr"]] = d.joint(name).qpos[0]
        for s, j in [("r", 64), ("l", 72)]:
            rot = Rotation.identity()
            for a in ("hip_flexion", "hip_adduction", "hip_rotation"):
                name = a + "_" + s
                rot = rot * Rotation.from_rotvec(
                    m.joint(name).axis * d.joint(name).qpos[0]
                )
            q[j : j + 4] = np.roll(rot.as_quat(), 1)
        return q

    def check(self, q, h=1e-6):
        L, R = self.eval(q)
        errors = []
        for kind, j, k in self.t["seed_joints"]:
            if kind == 4:
                continue
            for z in range(3 if kind == 3 else 1):

                def advance(step):
                    x = q.copy()
                    if kind == 3:
                        r = Rotation.from_quat(
                            np.roll(q[j : j + 4], -1)
                        ) * Rotation.from_rotvec(np.eye(3)[z] * step)
                        x[j : j + 4] = np.roll(r.as_quat(), 1)
                    else:
                        x[j] += step
                    return self.eval(x)[0]

                errors.append(abs((advance(-h) - advance(h)) / (2 * h) - R[:, k + z]))
        return np.max(errors, axis=0)

    def step(self, L, prev, activation, dt):
        L, prev = [np.ascontiguousarray(v, dtype=np.float64) for v in (L, prev)]
        fn = self.fiber
        a = np.asarray(activation, dtype=np.float64)
        if a.ndim:
            if self.vector is None:
                raise ValueError("rebuild CPU bridge for per-muscle activation")
            if a.shape != (416,):
                raise ValueError("activation shape")
            fn = self.vector
            a = np.ascontiguousarray(a)
            activation = a.ctypes.data
        if (
            L.shape != (416,)
            or prev.shape != (416,)
            or not (np.isfinite(dt) and dt > 0 and np.all((0 <= a) & (a <= 1)))
            or not (np.isfinite(L).all() and np.isfinite(prev).all())
        ):
            raise ValueError("state")
        result = np.empty((3, 416))
        fn(
            self.ft,
            L.ctypes.data,
            prev.ctypes.data,
            activation,
            dt,
            *(x.ctypes.data for x in result),
        )
        if not np.isfinite(result).all():
            raise ValueError("fiber")
        return result
