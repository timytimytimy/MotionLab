"""Offline Web poses and free-standing state cache. Preserve old cache keys."""

import hashlib
import inspect
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from motionlab.body.anatomy import measurements, stand_state
from motionlab.body.physics import mj
from motionlab.body.subjects import standing


def portable_model_digest(binary, paths):
    """Ignore only the installation directory of the final skybox texture.

    Relocating an identical runtime changes the absolute asset pathname in
    MuJoCo 3.16's MJB and the length of the path table. All compiled arrays,
    including the texture bytes and physical data, remain in the digest.
    Fall back to the original digest on an unrecognized layout.
    """
    suffix = b"/musclemimic_models/model/scene/musclemimic_skybox.png\0"
    if mj.__version__ != "3.16.0" or not paths.endswith(suffix):
        return hashlib.sha256(binary)
    raw = binary.tobytes()
    start = raw.find(paths)
    prefix = paths[: -len(suffix)].split(b"\0")[-1]
    size = np.int64(len(paths)).tobytes()
    index = raw.find(size, 0, 1024)
    if (
        not prefix.startswith(b"/")
        or start < 1024
        or index < 0
        or raw.count(size, 0, 1024) != 1
        or raw.find(paths, start + 1) != -1
    ):
        return hashlib.sha256(binary)
    end = start + len(paths) - len(suffix)
    digest = hashlib.sha256(b"relocated-skybox-v1\0")
    digest.update(raw[:index])
    digest.update(np.int64(len(paths) - len(prefix)).tobytes())
    digest.update(memoryview(raw)[index + len(size) : end - len(prefix)])
    digest.update(memoryview(raw)[end:])
    return digest


def reset_digest(m, web, widths, s, *, portable=False):
    """Bind the reset cache to exactly this model, reference and offline solver."""
    import clarabel
    import scipy

    binary = np.empty(mj.mj_sizeModel(m), np.uint8)
    mj.mj_saveModel(m, None, binary)
    digest = (
        portable_model_digest(binary, m.paths) if portable else hashlib.sha256(binary)
    )
    deps = [mj, np, scipy, clarabel]
    key = [list(widths), list(s.values()), [lib.__version__ for lib in deps]]
    digest.update(json.dumps(key).encode())
    body = Path(__file__).resolve().parent
    digest.update((body / "physics.py").read_bytes())
    digest.update((body / "subjects.py").read_bytes())
    # Scope the cache to the actual constructor, independent of optional tools.
    digest.update(inspect.getsource(stand_state).encode())
    for name in ("web-40.npz", "web-60.npz"):
        digest.update((web / name).read_bytes())
    return digest.hexdigest()


def load_starts(m, web, widths, s, device, dtype, cache=None, *, pitch=15.0):
    """Keep different foot orientations in separate, reproducible reset archives."""
    if not np.isfinite(pitch):
        raise ValueError("Invalid foot orientation")
    if cache is not None and pitch != 15.0:
        cache = cache / ("pitch-" + float(pitch).hex())
    path = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / (reset_digest(m, web, widths, s, portable=True) + ".npz")
        source = (
            path
            if path.is_file()
            else cache / (reset_digest(m, web, widths, s) + ".npz")
        )
    if path is not None and source.is_file():
        with np.load(source, allow_pickle=False) as data:
            states = data["initial"]
            if hashlib.sha256(states.tobytes()).hexdigest() != str(data["digest"]):
                raise ValueError("Corrupt standing poses")
    else:
        states = np.stack([stand_state(m, standing(m, web, w, pitch=pitch)) for w in widths])
    if (
        states.shape != (len(widths), m.nq + m.nv + m.na)
        or states.dtype != np.float64
        or not np.isfinite(states).all()
        or np.any(states[:, m.nq : m.nq + m.nv])
        or np.any((states[:, -m.na :] < 0) | (states[:, -m.na :] > 1))
    ):
        raise ValueError("Invalid free-standing reset")
    initial = torch.as_tensor(states)
    condition = torch.as_tensor(
        np.stack([measurements(m, row.numpy()) for row in initial])
    )
    for w, actual in zip(widths, condition[:, 0], strict=True):
        if abs(w - actual.item() * 1000) > 0.5:
            raise ValueError("Wrong heel distance")
    if path is not None and not path.exists():
        with NamedTemporaryFile(dir=cache, delete=False) as tmp:
            np.savez(
                tmp, initial=states, digest=hashlib.sha256(states.tobytes()).hexdigest()
            )
        Path(tmp.name).replace(path)
    return initial.to(device=device, dtype=dtype), condition.to(device)
