"""Audit UTF-8 frame fingerprints in order, never drop infeasible frames."""
from pathlib import Path
import sys
from collections import Counter

def records(directory):
    data = [row.split() for row in (Path(directory) / 'all').read_text().splitlines()]
    assert len(data) == 6222
    assert len({tuple(row[:4]) for row in data}) == len(data)
    return data

base, full, fixed, quick = map(records, sys.argv[1:])
gaps = Counter()
for a, b, c, d in zip(base, full, fixed, quick, strict=True):
    assert a == b, (a, b)
    assert a[:4] == c[:4] == d[:4]
    assert c[:5]+c[6:8] == d[:5]+d[6:8], (c, d)
    assert a[6] == d[6]
    gaps[a[0]] += int(a[5])
print('All 6222 paired rows match. Unresolved frames:', dict(gaps))
