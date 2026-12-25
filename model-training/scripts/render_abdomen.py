"""Re-run the same online controller before and after OpenSim transfer."""

import sys
from pathlib import Path

from abdomen import mapped, reference
from floor_grip import model, run
from render_floor import capture, encode
from spine_load import evaluate


def movie(path, donor):
    ref = reference(donor)
    runs = []
    for mass in (10, 5):
        runs.append(
            capture(
                True,
                True,
                model=model("r", mass, wrist=True),
                simulate=lambda m, cb: run(m, record=cb),
            )
        )
    for mode in ("stock", "curve"):
        with mapped(ref, mode) as m:
            runs.append(
                capture(
                    False,
                    False,
                    model=m,
                    simulate=lambda m, cb: evaluate(
                        m, 2, 0, record=cb, thoracolumbar=True, online=True
                    ),
                )
            )

    def panel(i, label, x, y, r):
        if i < 2:
            return
        a = r["initial"]
        label(x + 406, y + 95, "初始被动力矩", 17)
        label(
            x + 406,
            y + 128,
            f"{a['passive_Nm']:+.2f} N·m",
            22,
            "#6de3cf" if i == 3 else "#ffa764",
        )
        label(x + 406, y + 193, "峰值约束力矩", 17)
        label(x + 406, y + 226, f"{r['peak_constraint_Nm']:.2f} N·m", 22)

    encode(
        path,
        runs,
        [
            "自由腕  /  10 kg 短杆",
            "自由腕  /  5 kg 短杆",
            "独立胸腰  /  原肌肉映射",
            "独立胸腰  /  OpenSim 曲线迁移",
        ],
        "自由腕抓握与胸腰独立控制",
        "上排为右手台架，前臂按轨迹提升。下排为空载站立，使用同一控制器。橙点标记 T12–L1。",
        panel,
    )


if __name__ == "__main__":
    movie(sys.argv[2], Path(sys.argv[1]))
