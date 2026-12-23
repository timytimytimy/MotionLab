"""Fetch the pinned upstream revision. Verify git blob ids before any imports."""
import ast
import hashlib
from pathlib import Path
import urllib.request
import time

commit = 'f6460312215a22a9a6f400e8ca7a0cf826ffad9b'
spec = ast.parse(Path('experiments/scapula/run.py').read_text())
model = next(ast.literal_eval(s.value) for s in spec.body if isinstance(s, ast.Assign) and s.targets[0].id=='MODEL')
code = next(s.value for s in spec.body if isinstance(s, ast.Assign) and s.targets[0].id=='BLOBS')
for key, value in zip(code.keys, code.values):
    name = model if isinstance(key, ast.Name) else ast.literal_eval(key)
    target = Path('rmr') / name
    target.parent.mkdir(parents=True,exist_ok=True)
    for count in range(3):
        try:
            url = f'https://raw.githubusercontent.com/ComputationalBiomechanicsLab/rmr-solver-py/{commit}/{name}'
            with urllib.request.urlopen(url,timeout=25) as res:
                data = res.read()
            if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=ast.literal_eval(value):
                raise ValueError('Wrong blob '+name)
            target.write_bytes(data)
            break
        except OSError:
            if count==2:
                raise
            time.sleep(2**count)
