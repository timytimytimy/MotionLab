"""Visualize right pulse minus hold; angular distances use SO(3), not Euler sums."""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def plot(path, local_path):
    with local_path.open() as f:
        (row,) = [
            r for r in csv.DictReader(f) if r["channel"] == "probe_TrapeziusScapula_M_r"
        ]
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if r["axis"] == "sternoclavicular_r2"]
    series = {(r["side"], int(r["t_ms"])): r for r in rows}
    if len(rows) != 8 or len(series) != 8:
        raise ValueError("incomplete")
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 860 515",
        width="860",
        height="515",
    )

    def add(name, **attr):
        return ET.SubElement(
            root, name, {k.replace("_", "-"): str(v) for k, v in attr.items()}
        )

    def label(x, y, t, col="#cadae8", size=14):
        add(
            "text", x=x, y=y, fill=col, font_size=size, font_family="sans-serif"
        ).text = t

    add("rect", width=860, height=515, rx=14, fill="#0b2031")
    label(33, 40, "右侧斜方肌单路激励后，谁在转动？", "white", 23)
    label(
        33, 70, "世界坐标下各骨段相对保持组的旋转差  /  度     ·     物理步长 0.25 ms"
    )
    groups = [
        ("r", "torso_world_deg", "躯干", "#ffab68"),
        ("r", "blade_world_deg", "右肩胛", "#54ded0"),
        ("l", "blade_world_deg", "左肩胛", "#a8afff"),
    ]
    top = max(float(series[s, t][k]) for s, k, _, _ in groups for t in (15, 20, 25, 30))
    if top <= 0:
        raise ValueError("zero response")
    for i, (side, key, title, col) in enumerate(groups):
        label(40 + i * 220, 109, "━  " + title, col, 16)
        for j, t in enumerate((15, 20, 25, 30)):
            v = float(series[side, t][key])
            x = 57 + j * 201 + i * 55
            h = 195 * v / top
            add("rect", x=x, y=350 - h, width=40, height=h, fill=col, rx=2)
            label(x - 1, 342 - h, f"{v:.3f}", col, 13)
            if i == 1:
                label(x, 380, f"{t} ms")
    add("line", x1=33, x2=825, y1=350, y2=350, stroke="#8199ab")
    label(
        33, 410, "指令施加于 10–20 ms。每组为一个时刻，转角只反映变化幅度，不代表方向。"
    )
    label(33, 451, "相对躯干的峰值角差  /  整个 30 ms 回放", "white", 17)
    label(33, 488, f"右肩胛   {float(row['scap_r_deg']):.3f}°", "#54ded0", 19)
    label(314, 488, f"左肩胛   {float(row['scap_l_deg']):.3f}°", "#a8afff", 19)
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    print(plot(Path(sys.argv[1]), Path(sys.argv[2])))
