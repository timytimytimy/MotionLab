"""Solve 100 kg bench combinations at the default GH limit and -5 degree shift."""
import os

# The process pool already parallelizes across postures.
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from strength import solve, upstream, osIM, fit, new_model, prepare, geometry


def process(path, *, root, dest):
    target = dest / path.name
    if target.exists() and not json.loads(target.read_text())["errors"]:
        return
    frames = json.loads(path.read_text())
    rmr, _ = upstream(root)
    osIM.Logger.setLevelString('error')
    poses = list(fit(new_model(root), frames, skip_unreachable=True, adapt_reach=True))
    rows, errors = [], []
    for f in prepare(new_model(root), rmr, poses, 100):
        t = round(f.pose.phase * 100)
        r = f.pose.retract
        try:
            gh, limb, arms, _ = geometry(f)
            external = limb + np.cross(f.pose.bar - gh, [-f.force, 0, 0])
            need, solutions = solve(f, 2, arms, external)
            rows.append([t, r, f.pose.audit['lower_mm'], need, solutions])
        except (RuntimeError, ValueError) as exc:
            errors.append([t, r, str(exc)])
    if len(rows) + len(errors) != len(poses):
        raise ValueError(f'Incomplete solve for {path.name}')
    tmp = target.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(rows=rows, errors=errors), separators=(',', ':'), allow_nan=False))
    tmp.replace(target)
    return len(poses), len(errors)


if __name__ == '__main__':
    root, src, dest = (Path(arg).resolve() for arg in sys.argv[1:4])
    dest.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    paths = sorted(src.glob('*.json'))
    if not paths:
        sys.exit('No input poses found')
    failures = 0
    with ProcessPoolExecutor(max_workers=min(8, len(paths))) as pool:
        worker = partial(process, root=root, dest=dest)
        for i, result in enumerate(pool.map(worker, paths)):
            if result:
                failures += result[1]
                print(round(time.monotonic() - start, 2), i, paths[i].name, *result, flush=True)
    if failures:
        sys.exit(f'{failures} solver errors. Inspect the errors arrays, then retry before packing.')
