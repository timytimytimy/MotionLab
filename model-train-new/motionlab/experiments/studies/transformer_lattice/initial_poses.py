"""Convert only the published KINESIS 2.0 Legs+Back training pose cache to arrays.

Use a local Python environment with joblib, independent of MotionLab's training
environment. No model weights, sampled test frames or reference motion files.
"""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

SHA256 = "4da75e39ad89ff03f9462964108486542f990a7c87aaeba1d680c30df0b896b6"


def convert(src, dest):
    raw = src.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Expected the pinned official initial_pose_train.pkl")
    from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler

    class PoseReader(NumpyUnpickler):
        def find_class(self, module, name):
            allow = {
                ("numpy", "dtype"): np.dtype,
                ("numpy", "ndarray"): np.ndarray,
                ("joblib.numpy_pickle", "NumpyArrayWrapper"): NumpyArrayWrapper,
            }
            if (module, name) == ("numpy.core.multiarray", "scalar"):
                try:
                    from numpy._core.multiarray import scalar
                except ImportError:
                    from numpy.core.multiarray import scalar
                return scalar
            if (module, name) not in allow:
                raise ValueError(f"Unexpected pose cache type: {module}.{name}")
            return allow[module, name]

    cache = PoseReader(str(src), BytesIO(raw), mmap_mode=None).load()
    rows = [(int(i), float(t), x) for i, clip in cache.items() for t, x in clip.items()]
    ids, times, poses = zip(*rows)
    qpos = np.asarray(poses, dtype=np.float64)
    if qpos.shape != (len(rows), 53) or not np.isfinite(qpos).all():
        raise ValueError("Legs+Back poses must be finite 53-vectors")
    if not np.isfinite(times).all() or len(set(zip(ids, times))) != len(rows):
        raise ValueError("Invalid motion ID or time")
    with dest.open("xb") as f:
        np.savez_compressed(
            f, motion_id=np.array(ids), time_s=np.array(times), qpos=qpos
        )
    return len(cache), len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print("motions, frames:", convert(args.source, args.destination))
