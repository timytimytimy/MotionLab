"""Verify the original machine's exact fingerprint before accepting libm roundoff."""

from pathlib import Path
from types import SimpleNamespace
import numpy as np

from motionlab.data.examples import PROVENANCE_FIELDS
from .anatomy import DETAIL_FIELDS, fingerprint

FIELDS = PROVENANCE_FIELDS + DETAIL_FIELDS


def check_body(m, expected, archive):
    actual = fingerprint(m)
    if expected == actual:
        return {}
    # No hash-only override. Supply original arrays from the machine where the
    # body was compiled. These are read-only evidence and never copied into m.
    sidecar = Path(archive).parent / (expected + ".npz")
    if not sidecar.is_file():
        raise ValueError(f"Missing original compiled body {expected}")
    with np.load(sidecar, allow_pickle=False) as f:
        original = {k: f[k] for k in FIELDS}
    return certify(m, expected, original)


def certify(m, expected, original):
    if (
        set(original) != set(FIELDS)
        or fingerprint(SimpleNamespace(opt=m.opt, **original)) != expected
    ):
        raise ValueError("Original body or solver metadata failed its hash")
    # Absolute/relative binary roundoff in construction only. Do not modify
    # physical parameters, reset criteria or any rollout acceptance threshold.
    errors = {}
    for name, source in original.items():
        target = getattr(m, name)
        if source.shape != target.shape or source.dtype != target.dtype:
            raise ValueError("Different field layout: " + name)
        if np.array_equal(source, target):
            continue
        if (
            source.dtype != np.float64
            or not np.isfinite(source).all()
            or not np.isfinite(target).all()
        ):
            raise ValueError("Different topology or invalid body: " + name)
        scale = np.maximum(1.0, np.abs(source))
        diff = np.abs(source - target)
        if np.any(diff > 256 * np.finfo(np.float64).eps * scale):
            raise ValueError("Physical input changed: " + name)
        errors[name] = float(diff.max())
    return errors


def export_body(archive):
    from .anatomy import assemble, source

    m = assemble(source(archive))
    path = archive.parent / (fingerprint(m) + ".npz")
    with path.open("xb") as out:
        np.savez_compressed(out, **{k: getattr(m, k) for k in FIELDS})
    return path


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    print(export_body(p.parse_args().archive))
