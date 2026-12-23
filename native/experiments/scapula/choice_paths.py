"""Select a coherent path through the discrete quasi-static posture grid."""

import argparse
import csv
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
PHASES = (0.51, 0.62, 0.66, 0.72, 0.78, 0.82, 0.86, 0.9)
MASSES = (16, 32, 40)
SHIFTS = (-5, 0, 5)
CAPS = (10, 5, 0)


def read(file):
    with file.open() as src:
        return [
            {k: float(v) if v else None for k, v in r.items()}
            for r in csv.DictReader(src)
        ]


def write(file, rows):
    with file.open("w") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: format(v, ".9g") if v is not None else "" for k, v in row.items()}
            )


def best(grid, kg, cap, step=2.5, shift=None):
    prev = {}
    for i, t in enumerate(PHASES):
        curr = {}
        for row in grid:
            r, e = row["retract"], row["shift"]
            if (
                row["t"] != t
                or row["kg"] != kg
                or r > cap
                or row["base_cost"] is None
                or (shift is not None and e != shift)
            ):
                continue
            opts = (
                [
                    value
                    for (a, b), value in prev.items()
                    if abs(a - r) <= step and abs(b - e) <= 5
                ]
                if i
                else [(0, [])]
            )
            if opts:
                cost, path = min(opts, key=lambda pair: pair[0])
                curr[r, e] = (cost + row["base_cost"], path + [row])
        if not curr:
            raise ValueError(("No continuous path", kg, cap, t))
        prev = curr
    return min(prev.values(), key=lambda pair: pair[0])[1]


def paths(grid):
    return [
        dict(cap=cap, **row)
        for kg in MASSES
        for cap in CAPS
        for row in best(grid, kg, cap)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    file = args.out / "choice_grid.csv"
    if args.source:
        grid = [
            row
            for kg in MASSES
            for shift in SHIFTS
            for row in read(args.source / f"{kg}.{shift}.csv")
        ]
        write(file, grid)
    write(args.out / "choice_paths.csv", paths(read(file)))
