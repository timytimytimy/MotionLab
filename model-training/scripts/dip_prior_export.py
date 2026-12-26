"""Extract a named output factor only. Keep this derived weight file private."""

import argparse
import hashlib

import numpy as np
import torch
from body_cpu import fixture
from w0_weights import SHA

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("output")
    a = p.parse_args()
    with open(a.checkpoint, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("checkpoint identity")
        f.seek(0)
        w = torch.load(f, map_location="cpu", weights_only=True)["pi"][
            "dec.8.weight"
        ].numpy()
    m = fixture(False).compile()
    names = [m.actuator(i).name for i in range(m.nu)]
    if len(set(names)) != 354 or w.shape != (354, 256):
        raise ValueError("teacher contract")
    np.savez(a.output, names=names, factor=w)
