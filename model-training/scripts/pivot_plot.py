"""Paired native dynamics with the sole difference of a thumb pivot."""

import sys
from pathlib import Path

from floor_grip import model, run
from intrinsic_map import donor
from native_report import save
from thumb_pivot import install, pivot


def compare(folder):
    p, _ = pivot(donor(folder)[0])
    rows = []
    for group in ("original", "offset"):
        m = model("r", 5, wrist=True)
        if group == "offset":
            install(m, "r", p)

        def record(m, d, row):
            rows.append(
                dict(
                    group=group,
                    t_ms=row[0],
                    low_mm=row[1],
                    hand_N=row[2],
                    ground_N=row[3],
                    peak_mm=row[4],
                )
            )

        run(m, "r", 0.25, hard=False, ellipse=True, record=record)
    return rows


def plot(rows):
    from xml.etree import ElementTree as ET

    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        viewBox="0 0 910 568",
        width="910",
        height="568",
    )

    def el(tag, **kw):
        return ET.SubElement(
            svg, tag, {k.replace("_", "-"): str(v) for k, v in kw.items()}
        )

    def label(x, y, t, size=14, color="#bed2e0"):
        el(
            "text", x=x, y=y, fill=color, font_size=size, font_family="sans-serif"
        ).text = t

    el("rect", width=910, height=568, rx=14, fill="#0b2031")
    label(32, 40, "同一控制下，改变拇指轴心后的 5 kg 短杠回放", 23, "white")
    label(
        32,
        69,
        "右手  /  腕可动  /  规定滑台抬升  /  原惯量  /  0.25 ms 步长  /  每 20 ms 取样",
    )
    colors = {"original": "#50ddd4", "offset": "#ffad68"}
    label(600, 40, "━  原轴心", 16, colors["original"])
    label(728, 40, "━  候选轴心", 16, colors["offset"])
    t = next(
        r["t_ms"]
        for r in rows
        if r["group"] == "offset" and r["t_ms"] > 1000 and r["ground_N"] > 0
    )
    for y, key, title in [
        (265, "low_mm", "杠片最低点相对地面高度  /  mm"),
        (480, "hand_N", "手对杠的竖直合力  /  N"),
    ]:
        label(32, y - 155, title, 16, "white")
        for v in (0, 20, 40, 60):
            h = y - 2.25 * v
            el("line", x1=76, x2=866, y1=h, y2=h, stroke="#2a495c")
            label(40, h + 5, str(v))
        for group, color in colors.items():
            points = " ".join(
                f"{76 + 0.395 * r['t_ms']:.2f},{y - 2.25 * r[key]:.2f}"
                for r in rows
                if r["group"] == group
            )
            el("polyline", points=points, stroke=color, stroke_width=2.7, fill="none")
        x = 76 + 0.395 * t
        el(
            "line",
            x1=x,
            x2=x,
            y1=y - 135,
            y2=y + 20,
            stroke="#ffad68",
            stroke_dasharray="4 4",
        )
    label(624, 124, f"{t / 1000:.2f} s  再次测到地面支撑", 14, colors["offset"])
    for k in range(5):
        label(66 + 197.5 * k, 530, f"{k / 2:.1f} s")
    return ET.tostring(svg, encoding="unicode")


if __name__ == "__main__":
    dest = Path(sys.argv[2])
    rows = compare(Path(sys.argv[1]))
    save(dest, "trace", rows)
    (dest / "pivot.svg").write_text(plot(rows) + "\n")
