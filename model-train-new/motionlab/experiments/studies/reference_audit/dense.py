"""Same inverse bound and tolerances as production, evaluated every 2 ms."""

from pathlib import Path

import numpy as np

from motionlab.body.high_flexion import source, tracking_body
from motionlab.body.subjects import Shape
from motionlab.data.clip_store import catalogue, load_record
from motionlab.evaluation.reference_quality import inverse_screen
from .review import LIBRARIES, OUT, write


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    donor = source(Path("runs/experiments/65/donor/knee.npz"))
    summary, flagged = [], []
    for library in LIBRARIES:
        root = Path(f"runs/teacher-{library}-v2")
        records = catalogue(root)
        # Start with the 20 ms outlier's body. No other change to the recipes.
        if library == "library":
            records = sorted(records, key=lambda x: x["case"]["slot"] // 3 != 9)
        previous = None
        for record in records:
            case = record["case"]
            shape = tuple(case["shape"])
            if shape != previous:
                m = tracking_body(donor, Shape(*shape))
                previous = shape
            a = load_record(root, record)
            ticks = np.arange(len(a["qpos"]))
            values, row = inverse_screen(m, dict(a, decision_frames=ticks))
            np.testing.assert_array_equal(ticks, values["inverse_ticks"])
            r = values["inverse_residuals"]
            f = values["inverse_foot_N"]
            np.testing.assert_allclose(
                r[a["inverse_ticks"]], a["inverse_residuals"], rtol=1e-8, atol=1e-8
            )
            bad = (r > 2).any(1) | (f <= 0).any(1)
            case_id = dict(
                library=library,
                slot=case["slot"],
                split=case["split"],
                file=record["file"],
            )
            summary.append(
                dict(
                    **case_id,
                    **row,
                    bad_ticks=int(bad.sum()),
                    force_peak_ms=2 * r[:, 0].argmax(),
                    moment_peak_ms=2 * r[:, 1].argmax(),
                    joint_peak_ms=2 * r[:, 2].argmax(),
                )
            )
            for i in np.flatnonzero(bad):
                flagged.append(
                    dict(
                        **case_id,
                        tick=i,
                        time_ms=2 * i,
                        force_N=r[i, 0],
                        moment_Nm=r[i, 1],
                        joint_Nm=r[i, 2],
                        min_foot_N=f[i].min(),
                        stored=i in a["inverse_ticks"],
                        depth_mm=a["depth_mm"][i],
                    )
                )
            write("all_ticks.csv", summary)
            if flagged:
                write("excess.csv", flagged)
            print(
                library,
                case["slot"],
                len(r),
                int(bad.sum()),
                r.max(0).round(4),
                flush=True,
            )


if __name__ == "__main__":
    main()
