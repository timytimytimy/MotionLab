"""Bounded, local MuJoCo binary reuse for families of independently built models.

Keep only the compressed byte difference from a freshly compiled template.
An opaque key supplied by the body builder must cover every other dependency.
"""

import hashlib
from pathlib import Path
import zlib
import numpy as np
import mujoco as mj
from .storage import Budget, GiB, InsufficientSpace, safe_file


def binary(m):
    b = np.empty(mj.mj_sizeModel(m), np.uint8)
    mj.mj_saveModel(m, None, b)
    return b


class ModelCache:
    def __init__(self, path, model, scope, *, limit=GiB):
        if not scope:
            raise ValueError("Missing build key")
        self.template = binary(model)
        self.base = hashlib.sha256(self.template)
        self.base.update(mj.__version__.encode())
        self.base.update(scope)
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.budget = Budget(path, limit=limit)
        self.maximum = 8 << 20

    def _load(self, path, key):
        if safe_file(path).st_size > self.maximum:
            raise ValueError("Model cache size")
        payload = path.read_bytes()
        if len(payload) < 65 or payload[:32] != key:
            raise ValueError("Model cache key mismatch")
        d = zlib.decompressobj()
        delta = d.decompress(payload[64:], len(self.template) + 1)
        if len(delta) != len(self.template) or not d.eof or d.unused_data:
            raise ValueError("Corrupted model cache")
        data = (np.frombuffer(delta, np.uint8) ^ self.template).tobytes()
        if hashlib.sha256(data).digest() != payload[32:64]:
            raise ValueError("Corrupted MJB")
        return mj.MjModel.from_binary_path("body.mjb", assets={"body.mjb": data})

    def get(self, descriptor, build):
        digest = self.base.copy()
        digest.update(descriptor)
        key = digest.digest()
        name = digest.hexdigest() + ".mjd"
        path = self.budget.root / name
        if path.exists():
            return self._load(path, key)
        m = build()
        raw = binary(m)
        if raw.shape != self.template.shape:
            return m
        payload = (
            key + hashlib.sha256(raw).digest() + zlib.compress(raw ^ self.template, 1)
        )
        if len(payload) <= self.maximum:
            try:
                self.budget.publish(name, len(payload), lambda f: f.write(payload))
            except (FileExistsError, InsufficientSpace):
                pass  # An optional cache must not evict a checkpoint.
        return m
