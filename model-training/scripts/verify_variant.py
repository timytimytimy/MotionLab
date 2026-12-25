"""Run in a new output directory. No training or checkpoint loading."""

import argparse
import csv
import json
from pathlib import Path

import mujoco as mj
from body_cpu import compile_body
from body_variant import LAT, build, fixed_humerus, lat_reference, shoulders, spinal
from grip_jig import jig, trial
from knee_paths import compare
from scan_back import scan


def lat_rows(m):
    results = []
    for row in list(scan(m))[:2]:
        name, n, lo, hi, x, y, arm, gain, count = row
        p = m.actuator(name).gainprm
        fiber = (hi - lo) / (p[1] - p[0])
        slack = lo - p[0] * fiber
        results.append(
            dict(
                name=name,
                n=n,
                lo_m=x,
                hi_m=y,
                slack_m=slack,
                fiber_m=fiber,
                max_normalized=(y - slack) / fiber,
                peak_arm_m=arm,
                peak_gain_N=gain,
                active_poses=int(count),
            )
        )
    return results


def investigate():
    base = compile_body()
    if (
        base.body_weldid[base.body("lumbar1").id]
        != base.body_weldid[base.body("torso").id]
    ):
        raise ValueError("baseline changed")
    result = {
        "formal_acceptance": False,
        "mujoco": mj.__version__,
        "stock": lat_rows(base),
    }
    lat_reference(base)
    result["mobl"] = lat_rows(base)
    # Control for force amplitude by restoring only the original Fmax.
    for key in LAT:
        a = base.actuator(key)
        a.gainprm[2] = a.biasprm[2] = 335.3
    result["mobl_lengths_only"] = lat_rows(base)
    del base
    m = build(True)
    result.update(
        spinal=spinal(m),
        independent=shoulders(m),
        fixed=fixed_humerus(m),
        combined=lat_rows(m),
        njnt=m.njnt,
        neq=m.neq,
        nu=m.nu,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--donor", type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)

    def save(name, x):
        (a.out / name).write_text(json.dumps(x, indent=2, allow_nan=False) + "\n")

    save("variant.json", investigate())
    with (a.out / "knee.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            "side deg snu_m snu_blend_m host_m host_blend_m step_error_m jac_error_m proximal_m middle_m distal_m".split()
        )
        writer.writerows(compare(a.donor))
    rows = []
    for side in "rl":
        for mass in (1, 5):
            m = jig(side, mass)
            for ms in (1, 2):
                for mode in (
                    ["passive", "hold", "release", "open"]
                    if mass == 1
                    else ["passive", "hold"]
                ):
                    rows.append(trial(m, side, ms, mode))
    save("grip.json", rows)


if __name__ == "__main__":
    main()
