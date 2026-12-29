"""Generate and review Web motion on the matching anatomy, without training."""

import json
from pathlib import Path

import numpy as np

from motionlab.body.high_flexion import assemble, fingerprint, source, tracking_body
from motionlab.body.physics import mj
from motionlab.body.subjects import Shape, standing
from motionlab.data.atg_reference import sample, web_guide
from motionlab.evaluation.atg_preview import TRACK, inspect
from motionlab.data.demonstration import produce
from motionlab.evaluation.reference_quality import measure
from motionlab.evaluation.pose_view import page, subject
from motionlab.experiments.workspace import workdir, MIB
from motionlab.infra.storage import digest
from motionlab.tasks.atg_preview import DEPTH_MM
from motionlab.tasks.squat_progress import PERIOD, BLOCK

ROOT = Path(__file__).resolve().parents[2]


def arguments(p):
    p.add_argument("out", type=Path)
    p.add_argument("--web", type=Path, default=Path("runs/web-source"))
    p.add_argument(
        "--donor", type=Path, default=Path("runs/experiments/65/donor/knee.npz")
    )
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--historical",
        action="store_true",
        help="Reproduce the original v1 lumbar chart and fixed-depth preview",
    )
    p.add_argument("--three", type=Path, default=ROOT.parent / "node_modules/three")


def generate(a):
    if (
        not (a.three / "build/three.module.min.js").is_file()
        or not (ROOT.parent / "src/motions/squat/geometry.js").is_file()
    ):
        raise FileNotFoundError(
            "Run in the complete MotionLab checkout with its Web dependencies installed"
        )
    fallback = "atg-reference.json" if a.historical else "neutral-reference.json"
    cfg = json.loads((a.config or ROOT / "configs" / fallback).read_text())
    inputs = source(a.donor)
    renders, library, metadata, rows = [], {}, [], []
    cases = cfg["cases"]
    if not 1 <= len(cases) <= 3 or len(set(case["id"] for case in cases)) != len(cases):
        raise ValueError("Use one to three unique body labels per comparison")
    with workdir(a.out, peak=128 * MIB) as run:
        for case in cases:
            name = case["id"]
            if not name.isalnum():
                raise ValueError("Use a simple alphanumeric label")
            m = (assemble if a.historical else tracking_body)(
                inputs, Shape(*case["shape"])
            )

            def verify(path):
                if a.historical:
                    return inspect(m, path, stand)
                trace, row, reasons = measure(m, path, stand, case)
                if reasons:
                    raise ValueError(f"Rejected reference {name}: {reasons} {row}")
                return trace, row

            if a.historical:
                stand = standing(m, a.web, case["width"], pitch=case["toe"])["stand"]
                info, guide = web_guide(m, stand, **cfg["web"], shin=case["shin"])
                path = sample(m, stand, guide, np.mean(DEPTH_MM), PERIOD, BLOCK)
            else:
                info, path, stand = produce(m, a.web, case)
            trace, _ = verify(path)
            file = run.root / f"{name}.npz"
            run.arrays(file.name, **path, **trace)
            with np.load(file, allow_pickle=False) as saved:
                loaded = dict(saved)
            verification, row = verify(loaded)
            for field, value in verification.items():
                np.testing.assert_array_equal(loaded[field], value)
            if (
                abs(row["heel_mm"] - case["width"]) > 0.5
                or abs(row["toe_deg"] - case["toe"]) > 0.05
            ):
                raise ValueError(
                    "The fitted footprint differs from the requested stance"
                )
            rows.append({"id": name, **row})
            metadata.append(
                dict(
                    case=case,
                    web=info,
                    sha256=digest(file),
                    physics=fingerprint(m),
                    actuators=m.nu,
                )
            )
            renders.append(subject(m, case, loaded, library))
            print(
                f"{name}   {row['depth_mm']:.2f} mm   {len(path['qpos'])} poses",
                flush=True,
            )
        run.csv("measurements.csv", rows)
        run.json(
            "manifest.json",
            dict(
                schema="myofullbody-kinematics/v1"
                if a.historical
                else "myofullbody-kinematics/v2",
                mujoco=mj.__version__,
                units="SI unless key has suffix",
                axes="forward left up",
                markers=TRACK,
                sides=["right", "left"],
                reference_only=True,
                donor=digest(a.donor),
                dt_s=m.opt.timestep,
                decision_s=BLOCK / 100,
                web_source="src/motions/squat/geometry.js",
                web_sha256=digest(ROOT.parent / "src/motions/squat/geometry.js"),
                seed_sha256={
                    n: digest(a.web / n) for n in ("web-40.npz", "web-60.npz")
                },
                cases=metadata,
            ),
        )
        html = page(renders, library, a.three)
        run.disk.publish("review.html", len(html), lambda f: f.write(html))
        print(run.root / "review.html")
