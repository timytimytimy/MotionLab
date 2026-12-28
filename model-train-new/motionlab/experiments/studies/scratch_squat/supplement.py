"""Fill sparse TRAINING cells with de novo Web -> physical teacher searches."""

import argparse
import json
from pathlib import Path

from motionlab.body.anatomy import key
from motionlab.body.subjects import Shape
from motionlab.data.cohort import training, labels
from motionlab.data.student_data import ledger
from motionlab.data.teacher import generate

TARGETS = (
    (330, (0.9658, 1.0013, 0.9585)),
    (260, (1.0305, 0.9849, 1.0317)),
    (360, (1.0369, 0.9904, 0.9692)),
    (320, (1.0128, 1.0032, 1.0566)),
    (330, (1.0076, 0.9868, 1.0231)),
    (380, (1.0254, 1.0051, 0.9396)),
    (300, (1.0369, 0.9904, 0.9692)),
    (290, (1.0305, 0.9849, 1.0317)),
    (310, (0.9658, 1.0013, 0.9585)),
)

# Entirely new training condition. Same overall duration, faster movement.
TEMPO = ((380, (1.0305, 0.9849, 1.0317)),)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("web", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--successes", type=int, default=3)
    parser.add_argument("--tempo", action="store_true")
    args = parser.parse_args()
    existing = {r["case"] for r in ledger()["conditions"]}
    allowed = set(labels(training(existing, 512))) - existing
    hits = 0
    for width, shape in TEMPO if args.tempo else TARGETS:
        if hits >= args.successes:
            break
        name = key(width, Shape(*shape))
        if name not in allowed:
            raise ValueError(f"Ineligible training cell {name}")
        folder = args.out / name
        if (folder / "admission.json").is_file():
            hits += int(json.loads((folder / "admission.json").read_text())["admitted"])
            print("already evaluated", name, flush=True)
            continue
        print("search", name, flush=True)
        generate(
            args.web,
            args.out,
            [width],
            shape,
            threads=args.threads,
            return_state=True,
            task="depth",
            movement_ticks=360 if args.tempo else 400,
        )
        record = json.loads((folder / "admission.json").read_text())
        hits += int(record["admitted"])
        print("evaluated", name, record["admitted"], flush=True)


if __name__ == "__main__":
    main()
