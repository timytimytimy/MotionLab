"""Adapter between a symmetric bench cycle and the shared adaptive sampler."""
import json
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np
from simulation.trajectory import adaptive

STEPS = 128
# Units: 33 N, elbow Nm, lowering mm, shoulder reaction N.
ABS = [8.]*33 + [.75, .4, 50.]
# Front end only needs to pick a time index. Reset samples at bottom and top.
TIME = np.arange(241)/240
GRID = STEPS * np.clip(np.maximum(1-TIME/.46, (TIME-.56)/.44), 0, 1)


def channels(row):
    if row is None or 'error' in row:
        return None
    return row['activeN'] + [row['elbowNm'], row['lowerMm'], row['reactionN']]


def serialize(data):
    return [v if np.isfinite(v).all() else None for v in data.round(5).tolist()]


def clips(evaluate):
    for data, indices, done in adaptive(STEPS, evaluate, ABS, grid=GRID):
        yield dict(frames=serialize(data), samples=len(indices), done=done)


class Paths:
    """Reuse the actual JS motion package, not a second implementation."""
    def __init__(self):
        self.lock = Lock()
        self.node = subprocess.Popen(['node', Path(__file__).with_name('bench_path.mjs')],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def get(self, **kw):
        with self.lock:
            self.node.stdin.write(json.dumps(dict(**kw, steps=STEPS))+'\n')
            self.node.stdin.flush()
            resp = json.loads(self.node.stdout.readline())
        if 'error' in resp:
            raise ValueError(resp['error'])
        return resp

    def close(self):
        self.node.stdin.close()
        self.node.wait(timeout=5)
