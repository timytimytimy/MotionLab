"""Read-only review of the 10-clip pilot. Never create labels or run an actor."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from motionlab.data.clip_store import catalogue, load_record, check_inverse
from motionlab.evaluation.pose_view import subject, page
from motionlab.experiments.settings import defaults
from motionlab.experiments.tracking import Library
from motionlab.experiments.workspace import workdir, MIB
from motionlab.tasks.reference_quality import acceptance, classify
from .review import check_frames

LABELS = {
    "contact": "双侧接触",
    "below": "髋低于膝",
    "parallel": "平行附近",
    "partial": "部分蹲",
    "shallow": "浅蹲",
}
PILOT = Path("runs/teacher-balanced-pilot-10")
OUTPUT = Path("runs/experiments/reference-audit-pilot")


def main():
    torch.set_num_threads(1)
    rows = catalogue(PILOT)
    if len(rows) != 10 or any(row["case"]["split"] != "train" for row in rows):
        raise ValueError("Expected 10 training clips in the pilot")
    if Counter(classify(r["metrics"]) for r in rows) != Counter(
        dict.fromkeys(LABELS, 2)
    ):
        raise ValueError("Incomplete depth coverage")
    args = SimpleNamespace(**dict(defaults["track"], slots=None, threads=1))
    lib = Library(PILOT, Path("runs/experiments/65/donor/knee.npz"), args)
    meshes, scenes, table = {}, [], []
    for row, m, ref in zip(lib.rows, lib.models, lib.clips, strict=True):
        case, metric = row["case"], row["metrics"]
        slot = case["slot"]
        data = load_record(PILOT, row)
        check_inverse(metric, data)
        if acceptance(data, metric) or classify(metric) != case["measured_grade"]:
            raise ValueError("Pilot no longer meets the screening criteria")
        checks = check_frames(m, data, ref)
        scenes.append(
            subject(
                m,
                dict(**case, id=f"{slot:02d}", label=LABELS[classify(metric)]),
                data,
                meshes,
            )
        )
        table.append(
            dict(
                slot=slot,
                grade=classify(metric),
                tries=case["attempt"] + 1,
                femur=case["shape"][0],
                shin=case["shape"][1],
                lumbar=case["shape"][2],
                width_mm=case["width"],
                toe_deg=case["toe"],
                arms=case["arms"],
                depth_mm=metric["depth_mm"],
                spine_deg=metric["spine_max_deg"],
                limit_margin_deg=metric["margin_deg"],
                hip_below_knee_mm=metric["hip_below_knee_mm"],
                min_compression_mm=metric["min_compression_mm"],
                qualified_starts=sum(s["passed"] for s in lib.log if s["slot"] == slot),
                **checks,
            )
        )
    scenes.sort(key=lambda c: -max(c["metrics"][0]))
    with workdir(OUTPUT, peak=96 * MIB) as run:
        run.csv("pilot.csv", table)
        run.csv("qualification.csv", lib.log)
        html = page(scenes, meshes, Path("../node_modules/three"))
        run.disk.publish("review.html", len(html), lambda f: f.write(html))
        print("Qualified starts", len(lib.starts), "/", len(lib.log))
        print([x for x in lib.log if not x["passed"]])
        print(run.root / "review.html")


if __name__ == "__main__":
    main()
