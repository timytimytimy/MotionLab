"""Sagittal projection of actual donor geometry and isolated fixture output."""

import csv
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
from foot_donor import build

with open(sys.argv[2]) as f:
    rows = [
        r
        for r in csv.DictReader(f)
        if r["side"] == "r"
        and r["rule"] == "tension"
        and r["load_N"] == "200"
        and r["toe_deg"] == "0"
    ]
m = build(Path(sys.argv[1]), "r")
d = mj.MjData(m)
print(
    '<svg xmlns="http://www.w3.org/2000/svg" width="880" height="510" viewBox="0 0 880 510"><rect width="100%" height="100%" fill="#112439"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="16"><text x="32" y="40" font-size="23">固定后足 · 前足向上加载 200 N · 整趾角 0°</text>'
)
for row, y, title in zip(
    [rows[0], rows[2]], [166, 360], ["去除合并肌束", "合并肌束激活 25%"], strict=True
):
    d.qpos[0] = np.deg2rad(float(row["angle_deg"]))
    mj.mj_forward(m, d)

    def xy(p, y=y):
        return 81 + 1810 * p[0], y - 1810 * p[1]

    for i in range(1, 6):
        g = m.geom(f"s{i}").id
        x, z = xy(d.geom_xpos[g])
        print(
            f'<circle cx="{x:.2f}" cy="{z:.2f}" r="{1810 * m.geom_size[g, 0]:.2f}" fill="#5395b2" fill-opacity=".12" stroke="#719ebc"/>'
        )

    def line(points, color):
        txt = " ".join(f"{a:.2f},{b:.2f}" for a, b in map(xy, points))
        print(
            f'<polyline points="{txt}" stroke="{color}" stroke-width="4" fill="none"/>'
        )

    line([*d.xpos[1:], d.geom("s5").xpos], "#c0d8f6")
    line(d.wrap_xpos.reshape(-1, 3)[: d.ten_wrapnum[0]], "#ffc26c")
    for p in d.xpos[1:]:
        x, z = xy(p)
        print(f'<circle cx="{x:.2f}" cy="{z:.2f}" r="5" fill="#c0d8f6"/>')
    x, z = xy((d.geom("s3").xpos + d.geom("s4").xpos) / 2)
    print(
        f'<path d="M{x:.2f} {z + 78:.2f}v-70l-7 12m7 -12l7 12" fill="none" stroke="#45d4be" stroke-width="3"/>'
    )
    print(
        f'<text x="560" y="{y - 42}" font-size="20">{title}</text><text x="560" y="{y - 7}">跗中角　{float(row["angle_deg"]):.2f}°</text><text x="560" y="{y + 23}" fill="#ffc26c">筋膜张力　{float(row["pf_N"]):.1f} N</text><text x="560" y="{y + 53}">肌腱力　{float(row["fdb_N"]):.1f} N</text>'
    )
print(
    '<text x="32" y="483">圆为接触球投影，折线连接骨段原点与肌腱路径点。静态夹具只允许跗中关节转动。</text></g></svg>'
)
