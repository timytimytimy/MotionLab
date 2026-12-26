"""Recheck the six public controls and plot valid windows, no extrapolation."""

import json
import sys
from math import isfinite
from pathlib import Path


def read(root):
    records = {}
    for h in [0.5, 0.25]:
        for name in ("original", "reserve", "economical"):
            r = json.loads((root / f"stand-{h}-{name}.json").read_text())
            rows = r["rows"]
            if (
                r["ms"] != h
                or r["allocation"] != name
                or not r["reason"].startswith("joint_range elbow_flex_")
            ):
                raise ValueError("condition or failure")
            if (
                len(rows) != 1 + r["valid_windows"]
                or not rows[-1]["t_ms"] < r["stop_ms"] <= rows[-1]["t_ms"] + 10
            ):
                raise ValueError("stop time")
            for j, row in enumerate(rows):
                if j * 10 != row["t_ms"] or (
                    j
                    and not all(
                        isfinite(row[k])
                        for k in ("momentum_Ns", "slip_mm", "support_N")
                    )
                ):
                    raise ValueError("window")
                for s in "lr":
                    a = row["elbows"][s]
                    if (
                        not all(map(isfinite, a.values()))
                        or not a["lower_Nm"] <= a["need_Nm"] <= a["upper_Nm"]
                        or a["angle_deg"] < a["lower_deg"]
                    ):
                        raise ValueError("domain or range")
                    if not j and abs(a["need_Nm"] - a["bias_Nm"]) > 1e-3:
                        raise ValueError("initial mismatch")
            records[h, name] = r
    return records


def render(records):
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="980" height="475" viewBox="0 0 980 475"><rect width="980" height="475" fill="#f4f7f9"/><g font-family="system-ui,sans-serif" fill="#17344a" font-size="16">',
        '<text x="42" y="44" font-size="23" font-weight="bold">站立对照　同一初始关节角，不同肌肉募集</text>',
        '<text x="42" y="79">左肘屈曲角（度）　曲线仅到最后完整窗口，右列为首次越界时间（ms）</text>',
    ]

    def x(t):
        return 76 + 2 * t

    def y(a):
        return 380 - 20 * a

    for a in (0, 3, 6, 9, 12):
        items.append(
            f'<path d="M76 {y(a)}h560" stroke="#cbd7df"/><text x="40" y="{y(a) + 5}">{a}</text>'
        )
    for t in range(0, 281, 40):
        items.append(f'<text x="{x(t)}" y="409" text-anchor="middle">{t}</text>')
    items.append(
        '<text x="673" y="132">募集方法</text><text x="794" y="132">0.5 ms</text><text x="881" y="132">0.25 ms</text>'
    )
    for i, (name, title, color) in enumerate(
        [
            ("original", "原始解", "#b44923"),
            ("reserve", "最小峰值", "#4c60a6"),
            ("economical", "最小平方和", "#007568"),
        ]
    ):
        top = 181 + i * 62
        items.append(f'<text x="673" y="{top}" fill="{color}">{title}</text>')
        for j, h in enumerate((0.5, 0.25)):
            r = records[h, name]
            points = " ".join(
                f"{x(v['t_ms'])},{y(v['elbows']['l']['angle_deg']):.2f}"
                for v in r["rows"]
            )
            dash = 'stroke-dasharray="5 6"' if j else ""
            items.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{2 if j else 4}" {dash}/><text x="{794 + j * 87}" y="{top}">{r["stop_ms"]:g}</text>'
            )
    items.append(
        '<text x="42" y="451">时间（ms）　实线 0.5 ms，虚线 0.25 ms，两档几乎重合。六次均因肘关节越界终止。</text></g></svg>'
    )
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    print(render(read(Path(sys.argv[1]))), end="")
