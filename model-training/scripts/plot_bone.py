"""Paired distances for actual compiled finger meshes. No vertex redistribution."""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def plot(path):
    with path.open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["ms"]) == 0.25]
    root = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="900",
        height="548",
        viewBox="0 0 900 548",
    )

    def add(name, **attr):
        return ET.SubElement(
            root, name, {k.replace("_", "-"): str(v) for k, v in attr.items()}
        )

    def txt(x, y, text, color="#c0d0ea", size=15):
        add(
            "text", x=x, y=y, font_size=size, fill=color, font_family="sans-serif"
        ).text = text

    add("rect", width=900, height=548, rx=14, fill="#0b2031")
    txt(32, 42, "握杠前 300 ms   /   右手指骨与 29 mm 杠身", "white", 24)
    txt(
        32,
        74,
        "骨网格顶点到杠面的最小有符号距离（mm）  ·  负值表示进入杠内  ·  物理步长 0.25 ms",
    )
    modes = [
        ("host", "原模型"),
        ("no_rotor", "去附加惯量"),
        ("shape", "胶囊惯量"),
        ("both", "两项同时改"),
    ]
    for j, (mode, title) in enumerate(modes):
        x = 179 + 174 * j
        txt(x + 22, 117, title, "white", 16)
        for i in range(8):
            body = str(2 + i // 2) + ("midph_r" if i % 2 == 0 else "distph_r")
            (r,) = [r for r in rows if r["body"] == body and r["mode"] == mode]
            v = float(r["min_mm"])
            col = (
                "#a93437"
                if v < 0
                else "#155951"
                if float(r["plane_min_mm"]) > 0
                else "#6c5729"
            )
            y = 136 + 42 * i
            if not j:
                txt(
                    34,
                    y + 23,
                    "食中环小"[i // 2] + "指  ·  " + ("中节" if not i % 2 else "远节"),
                )
            add("rect", x=x, y=y, width=162, height=36, rx=5, fill=col)
            txt(x + 50, y + 25, f"{v:+.2f}", "white", 18)
    txt(32, 504, "绿  已证明逐帧分离      红  存在骨顶点越界      黄  仅凭顶点不能确认")
    txt(
        32,
        529,
        "只显示四指中、远节。完整统计覆盖每侧 15 块骨网格。几何分离不代表接触力正确。",
        size=13,
    )
    return ET.tostring(root, encoding="unicode")


if __name__ == "__main__":
    print(plot(Path(sys.argv[1])))
