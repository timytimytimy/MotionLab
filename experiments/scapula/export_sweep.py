"""Export a self-contained, offline audit viewer without modifying the web editor."""

import json
import sys
from pathlib import Path

from check_sweep import TIMES, WEIGHTS, audit, audit_arms

ROOT = Path(__file__).resolve().parent
LABELS = [
    "斜方肌·肩胛中部",
    "斜方肌·肩胛上部",
    "斜方肌·肩胛下部",
    "斜方肌·锁骨上部",
    "前锯肌·下束",
    "前锯肌·中束",
    "前锯肌·上束",
    "菱形肌·上束",
    "菱形肌·下束",
    "肩胛提肌",
    "喙肱肌",
    "三角肌·前束",
    "三角肌·后束",
    "三角肌·中束",
    "背阔肌·上束",
    "背阔肌·中束",
    "背阔肌·下束",
    "胸大肌·锁骨束",
    "胸大肌·胸肋下束",
    "胸大肌·胸肋中束",
    "大圆肌",
    "冈下肌·下束",
    "冈下肌·上束",
    "胸小肌",
    "小圆肌",
    "肩胛下肌·上束",
    "肩胛下肌·中束",
    "肩胛下肌·下束",
    "冈上肌·后束",
    "冈上肌·前束",
    "肱三头肌·长头",
    "肱二头肌·长头",
    "肱二头肌·短头",
]


def export(folder, dest):
    rows, bundles = audit(folder)
    names = [k[:-2] for k in next(iter(bundles.values())) if k.endswith("_a")]
    assert len(names) == len(LABELS) == 33 and names[23] == "PectoralisMinor"
    arms, torques = audit_arms(folder, bundles)
    data = {}
    for kg in WEIGHTS:
        paths = []
        for cap in (10, 0):
            track = []
            for t in TIMES:
                r = rows[kg, cap, t, "vertical"]
                muscles = bundles.get((kg, cap, t))
                geom = arms[cap, t]
                tq = torques.get((kg, cap, t))
                values = None
                if muscles:
                    values = [
                        [
                            round(muscles[n + "_active_N"], 3),
                            round(muscles[n + "_passive_N"], 3),
                            round(100 * muscles[n + "_a"], 3),
                            round(geom[n + "_mm"], 3),
                            round(geom[n + "_mm"] * muscles[n + "_active_N"] / 1000, 4),
                        ]
                        for n in names
                    ]
                track.append(
                    {
                        "v": values,
                        "capacity": geom["pec_capacity_Nm"],
                        "tq": tq,
                        "a": round(r["retract"], 2),
                        "gh": r["gh_N"],
                    }
                )
            paths.append(track)
        data[kg] = paths
    payload = json.dumps(
        [data, LABELS, names, TIMES],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )
    html = (ROOT / "sweep_template.html").read_text(encoding="utf-8")
    dest.write_text(html.replace("/*DATA*/null", payload), encoding="utf-8")


if __name__ == "__main__":
    export(ROOT / "results", Path(sys.argv[1]))
