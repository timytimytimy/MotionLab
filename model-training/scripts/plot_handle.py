"""Cross-section view of native fixed handle and projected phalanges."""

import sys

import mujoco as mj
from bone_rod import Rod
from handle_meter import mounted
from handle_reset import place
from scipy.spatial import ConvexHull


def draw(m, d, cx, title):
    rod = Rod(m)
    center = d.geom_xpos[rod.rod]
    print(f'<text x="{cx}" y="45" text-anchor="middle" font-size="18">{title}</text>')

    def xy(v):
        return (cx + 2350 * v[1], 230 - 2350 * v[2])

    for g, vertices in rod.mesh.items():
        name = m.body(m.geom_bodyid[g]).name
        color = (
            "#fdb869"
            if "thumb" in name or "first" in name
            else "#6dc9cf"
            if name.startswith("5")
            else "#91a6be"
        )
        points = vertices @ d.geom_xmat[g].reshape(3, 3).T + (d.geom_xpos[g] - center)
        outline = points[ConvexHull(points[:, 1:]).vertices]
        coords = " ".join(f"{u:.1f},{v:.1f}" for u, v in map(xy, outline))
        print(
            f'<polygon points="{coords}" fill="{color}" stroke="{color}" fill-opacity=".29" stroke-width="1.25"/>'
        )
    radius = 2350 * m.geom_size[rod.rod, 0]
    print(
        f'<circle cx="{cx}" cy="230" r="{radius:.2f}" fill="#a2c6e8" fill-opacity=".13" stroke="#edf9ff" stroke-width="2"/>'
    )
    low = min(v for _, v, _ in rod.distances(d)) * 1000
    print(
        f'<text x="{cx}" y="410" text-anchor="middle">最近骨顶点 {low:+.2f} mm</text>'
    )


if __name__ == "__main__":
    mm = int(sys.argv[1])
    m, d = mounted(mm)
    print(
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="490" viewBox="0 0 960 490"><rect width="100%" height="100%" fill="#132336"/><g fill="#eaf4fb" font-family="Noto Sans CJK SC,Microsoft YaHei,sans-serif" font-size="15">'
    )
    draw(m, d, 160, "沿用原起姿")
    place(m, d)
    draw(m, d, 480, "几何重置")
    m.opt.timestep = 0.00025
    mj.mj_step(m, d, nstep=1200)
    mj.mj_forward(m, d)
    draw(m, d, 800, "原生动力学 300 ms")
    print(
        f'<text x="35" y="461">{mm} mm 固定握把 · 轴向投影</text><text x="310" y="461" fill="#fdb869">拇指</text><text x="380" y="461" fill="#6dc9cf">小指</text><text x="486" y="461">圆为杠身，投影重叠需结合三维距离判断</text></g></svg>'
    )
