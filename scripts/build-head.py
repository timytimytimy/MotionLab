"""Offline, display-only portrait for MotionLab. Input is MPFB src/mpfb/data.
Use the pinned release and fitting instructions in assets/male-head.NOTICE.md.
Coordinates below are millimetres in that source mesh, not joint coordinates.
"""

import base64
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/build-head.py /path/to/mpfb2/src/mpfb/data")
source = Path(sys.argv[1])
output = Path(__file__).resolve().parents[1] / "assets" / "male-head.json"
# MPFB HM08 macro targets and local morphs. Substantial changes also
# require refitting eyelids, eyebrows, lip line and the hair boundary.
params = {
    "asian-male-young": 0.50,
    "caucasian-male-young": 0.45,
    "african-male-young": 0.05,
    "universal-male-young-maxmuscle-averageweight": 0.65,
    "head-square": 0.24,
    "chin-width-incr": 0.14,
    "chin-prominent-incr": 0.18,
    "eyebrows-trans-forward": 0.18,
    "head-fat-decr": 0.18,
}
vs = []
groups = defaultdict(list)
for line in (source / "3dobjs" / "base.obj").read_text().splitlines():
    if line.startswith("v "):
        vs.append([float(x) for x in line.split()[1:]])
    if line.startswith("g "):
        key = line.strip()[2:]
    if line.startswith("f "):
        groups[key].append([int(i.split("/")[0]) - 1 for i in line.split()[1:]])
v = np.array(vs)
for k, w in params.items():
    folder = "macrodetails" if "male-young" in k else k.split("-")[0]
    a = np.loadtxt(source / "targets" / folder / (k + ".target.gz"), ndmin=2)
    v[a[:, 0].astype(int)] += w * a[:, 1:]
v *= 100


def region(s):
    return np.unique([j for i in groups[s] for j in i])


def sub(p, q):
    """One Catmull-Clark pass. Keep the boundary until trimming the neck."""
    faces = p[q].mean(1)
    edges, ei, cnt = np.unique(
        np.sort(np.stack([q, np.roll(q, -1, axis=1)], axis=2).reshape(-1, 2), axis=1),
        axis=0,
        return_counts=True,
        return_inverse=True,
    )
    mid = p[edges].mean(1)
    ed = 2 * mid
    np.add.at(ed, ei, np.repeat(faces, 4, axis=0))
    ed /= 4
    ed[cnt == 1] = mid[cnt == 1]
    n = np.bincount(q.ravel(), minlength=len(p)).clip(1)
    s = np.zeros_like(p)
    np.add.at(s, q.ravel(), np.repeat(faces, 4, axis=0) + 2 * mid[ei])
    s = p * (1 - 3 / n[:, None]) + s / n[:, None] ** 2
    boundary = np.unique(edges[cnt == 1])
    s[boundary] = p[boundary]
    e = ei.reshape(-1, 4) + len(p)
    f = np.repeat(np.arange(len(q)) + len(p) + len(edges), 4).reshape(-1, 4)
    quads = np.stack([q, e, f, np.roll(e, 1, axis=1)], axis=2).reshape(-1, 4)
    return np.vstack([s, ed, faces]), quads


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def bell(x, s):
    return np.exp(-((x / s) ** 2))


def RGB(s):
    return np.array(list(bytes.fromhex(s)), float)


def mix(c, s, m):
    return c + (RGB(s) - c) * np.clip(m, 0, 1)[..., None]


def tri(q):
    return q[:, [0, 1, 2, 2, 3, 0]].reshape(-1, 3)


def crop(z):
    return 637 + 66 * smooth((98 - z) / 136)


q = np.array(groups["body"])
q = q[(v[q, 1] > 600).all(1)]
ix, ind = np.unique(q.ravel(), return_inverse=True)
p, q = sub(v[ix], ind.reshape(-1, 4))
q = q[(p[q, 1] >= crop(p[q, 2])).any(1)]
ix, ind = np.unique(q.ravel(), return_inverse=True)
p, q = p[ix], ind.reshape(-1, 4)
x, h, z = p.T
u = abs(x)
# Shape and narrow the neck ring below the jaw.
m = 1 - smooth((h - crop(z)) / 24)
p[:, 0] *= 1 - 0.21 * m * (1 - smooth((z - 71) / 36))
p[:, 1] += m * (crop(z) - h + 1)
p[:, 0] += np.sign(x) * 7 * bell(h - 706, 23) * bell(z - 26, 25) * smooth(u / 34)
p[:, 0] += np.sign(x) * 2.9 * bell(h - 686, 23) * bell(z - 87, 38)
p[:, 0] *= 1 - 0.052 * smooth((u - 70) / 9)
u = abs(x)


def profile(plane, verts, faces):
    a, b, c = verts[faces].transpose(1, 0, 2)
    d = b - a
    e = c - a
    det = d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]
    det[abs(det) < 1e-9] = 1e-9
    out = []
    for pt in plane:
        w = pt - a[:, :2]
        i = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / det
        j = (w[:, 1] * d[:, 0] - w[:, 0] * d[:, 1]) / det
        ok = (i >= -1e-6) & (j >= -1e-6) & (i + j <= 1.000001)
        out.append((a[:, 2] + i * d[:, 2] + j * e[:, 2])[ok].max(initial=-1000))
    return np.array(out)


def skin(X, Y):
    a = tri(q)
    f = a[
        (p[a, 2] > 15).all(1)
        & (p[a, 1] >= 735).all(1)
        & (p[a, 1] <= 823).all(1)
        & (p[a, 0] > 0).all(1)
    ]
    return profile(np.stack([X, Y], 1), p, f)


# Skin coloration with soft beard tint, lip separation and eyelids
eye = v[region("joint-l-eye")].mean(0)
eyesY = eye[1] - 1.8
face = smooth((z - 80) / 42)
ey = u - 31
c = np.tile(RGB("D99B7D"), (len(p), 1))
c = mix(
    c,
    "BD604E",
    0.22 * bell(u - 42, 24) * bell(h - 742, 19) * face
    + 0.3 * bell(u - 76, 11) * bell(h - 733, 25),
)
c = mix(c, "BC6457", 0.2 * bell(u, 17) * bell(h - 724, 16) * face)
c = mix(c, "7C544C", 0.32 * bell(ey, 22) * bell(h - eyesY - 3, 13) * face)
c = mix(c, "8A4D3B", 0.52 * bell(ey, 14) * bell(h - eyesY - 7, 2.5) * face)
c = mix(
    c,
    "42282A",
    0.98 * bell(ey, 14) * bell(h - (eyesY + 4.2 - 0.026 * ey**2 + 0.052 * ey), 1.36) * face,
)
c = mix(
    c,
    "8D493C",
    0.51 * bell(ey, 14) * bell(h - (eyesY - 3.8 + 0.020 * ey**2 + 0.052 * ey), 1.55) * face,
)
c = mix(c, "442520", 0.65 * bell(u - 9, 3.6) * bell(h - 718, 2.55) * smooth((z - 136) / 13))
c = mix(c, "875341", 0.25 * bell(u, 10) * bell(h - 712, 6) * face)
c = mix(c, "52464B", 0.19 * (1 - smooth((h - 669 - 0.012 * u**2) / 31)) * smooth((z - 32) / 66))
ml = 693 - 0.45 * bell(u - 13, 6) + 0.85 * bell(u - 21, 4)
lipmask = face * (1 - smooth((u - 16) / 8)) * bell(h - ml, 8)
c = mix(c, "AB5145", 0.93 * lipmask)
c = mix(c, "562A25", 0.9 * bell(h - ml, 1.55) * smooth((26 - u) / 6) * face)
c = mix(c, "632C23", 0.54 * bell(h - ml, 2.9) * bell(u - 22, 3) * face)
c = mix(c, "9B5E4E", 0.35 * bell(h - 675, 3.4) * bell(u, 17) * face)
c = mix(
    c, "462624", smooth((140 - z) / 7) * smooth((z - 105) / 6) * bell(h - 696, 12) * bell(u, 24)
)
c = mix(c, "90543E", 0.35 * bell(h - 746, 23) * bell(u - 76, 9) * bell(z - 49, 17))
c = mix(c, "995535", m * 0.5)
c = mix(c, "8E4339", 0.45 * bell(ey - 1, 15) * bell(h - eyesY + 4.0 - 0.013 * ey**2, 1.33) * face)
c = mix(
    c,
    "4A2924",
    0.66 * bell(ey, 14) * bell(h - (eyesY + 4.35 - 0.023 * ey**2 + 0.032 * ey), 0.94) * face,
)
c = mix(c, "754030", 0.2 * bell(ey - 1, 19) * bell(h - eyesY - 12, 6) * face)
c = mix(c, "804334", 0.25 * bell(u - 75, 13) * bell(z - 43, 10) * bell(h - 741, 14))
c = mix(c, "AA6658", 0.35 * bell(u - 18, 7) * bell(h - 719, 5) * face)
c = mix(c, "90543E", 0.24 * bell(h - 688, 15) * bell(u - 44, 12) * face)
c = mix(c, "75433F", 0.24 * bell(u, 20) * bell(h - 698, 4) * face)
c = mix(c, "572B24", 0.54 * bell(u - 9, 3.2) * bell(h - 717, 1.84) * smooth((z - 132) / 16))

# Very slight lift of mouth corners.
p[:, 1] += 1.99 * bell(u - 23, 12) * bell(h - 693, 11) * face
p[:, 1] += 0.65 * bell(ey, 13) * bell(h - eyesY - 4.8, 3.6) * face
parts = []


def add(pts, col, idx):
    parts.append((np.array(pts), np.array(col), np.array(idx)))


add(p, c, tri(q))


def grid(g, c, flip=False, loop=False):
    n, l, _ = g.shape
    ids = np.arange(n * l).reshape(n, l)
    if loop:
        ids = np.c_[ids, ids[:, 0]]
    fs = np.stack([ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]], axis=2).reshape(-1, 4)
    add(g.reshape(-1, 3), c.reshape(-1, 3), tri(fs[:, ::-1] if flip else fs))


for s in [-1, 1]:
    ang, d = np.meshgrid(
        np.arange(48) * np.pi / 24,
        [0.01, 1.9, 2.25, 2.55, 3.2, 4.8, 5.35, 5.7, 5.9, 6.18, 7, 8, 10, 12, 14, 15, 16, 16.7],
    )
    E = np.array([30.7, eyesY + 0.57, eye[2] - 0.94])
    R = 16.8
    X = E[0] + np.cos(ang) * d
    Y = E[1] + np.sin(ang) * d
    Z = E[2] + np.sqrt(R**2 - d**2) - 0.013 * (X - 31) ** 2
    G = np.stack([s * X, Y, Z], axis=2)
    tint = np.tile(RGB("EBE1D9"), X.shape + (1,))
    tint = mix(tint, "8F635C", 0.7 * smooth((d - 7) / 8) + 0.23 * smooth((Y - E[1]) / 3))
    tint = mix(tint, "281C1D", smooth((6.02 - d) / 0.4))
    tint = mix(
        tint,
        "925131",
        (0.57 + 0.23 * np.sin(-ang) + 0.08 * np.cos(13 * ang)) * smooth((5.56 - d) / 0.84),
    )
    tint = mix(tint, "15111A", smooth((2.88 - d) / 0.6))
    grid(G, tint, s == 1, True)
    for cx, cy, r in [(-2.5, 1.55, 0.87), (2.8, -1.9, 0.34)]:
        A, D = np.meshgrid(np.arange(12) * np.pi / 6, [0.01, r])
        X = E[0] + s * cx + np.cos(A) * D
        Y = E[1] + cy + np.sin(A) * D
        Z = E[2] + np.sqrt(R**2 - (X - E[0]) ** 2 - (Y - E[1]) ** 2) - 0.013 * (X - 31) ** 2 + 0.17
        G = np.stack([s * X, Y, Z], axis=2)
        grid(G, np.tile(RGB("FFFBEF"), X.shape + (1,)), s == 1, True)
    # Brow ribbon fitted directly to skin
    t, r = np.meshgrid(np.linspace(0, 1, 29), np.linspace(-1, 1, 7))
    X = 11 + 44 * t + 1.65 * r * (1 - t)
    Y = (
        eyesY
        + 12.6
        + 2.45 * np.sin(np.pi * (t - 0.09))
        - 4.2 * t**6
        + r * (3.25 - 0.84 * t + 1.05 * bell(t - 0.23, 0.23)) * (1 - t**5)
    )
    Z = skin(X.ravel(), Y.ravel()).reshape(X.shape) + 0.32 + 0.7 * (1 - r * r)
    G = np.stack([s * X, Y, Z], axis=2)
    tint = np.tile(RGB("352628"), X.shape + (1,))
    tint = mix(tint, "AF7052", 0.74 * abs(r) ** 2 + 0.52 * (1 - smooth(t / 0.14)) + 0.19 * t**6)
    grid(G, tint, s < 0)

# inner mouth
xx, yy = np.meshgrid(np.arange(-27, 28, 2), [683, 697, 704])
grid(np.stack([xx, yy, 140 - xx**2 * 0.014], 2), np.tile(RGB("422022"), xx.shape + (1,)))
# projecting head onto longitude/colatitude from center, excluding pinna
A = np.array([0, 771, 47])
unit = np.array([74, 99, 99])
P = (p - A) / unit
D = np.linalg.norm(P, axis=1)
az = np.arctan2(P[:, 0], P[:, 2])
inc = np.arccos(np.clip(P[:, 1] / D, -1, 1))
keep = (
    (h > 679)
    & ((z < 28) | (h > 778) | (z > 84) | (u < 64))
    & ((h > 772) | (z < 88))
    & ((h > 761) | (z < 26) | (u < 60))
)
az, inc, D = az[keep], inc[keep], D[keep]
a = np.r_[az, az - 2 * np.pi, az + 2 * np.pi]
interp = LinearNDInterpolator(np.array([a, np.tile(inc, 3)]).T, np.tile(D, 3), fill_value=1)
N = 174
M = 47
ang, time = np.meshgrid(np.arange(N) * 2 * np.pi / N - np.pi, np.linspace(0, 1, M) ** 1.29)
degrees = abs(ang) * 180 / np.pi
hr = PchipInterpolator(
    [0, 12, 24, 36, 43, 50, 58, 64, 68, 72, 76, 81, 90, 97, 107, 115, 129, 142, 159, 180],
    [
        820,
        822,
        822,
        818,
        817,
        808,
        803,
        788,
        771,
        748,
        752,
        771,
        778,
        773,
        753,
        725,
        716,
        709,
        697,
        694,
    ],
)
limit = (
    hr(degrees)
    + 2 * np.sin(ang * 6)
    + 0.7 * np.sin(ang * 19)
    + 0.31 * np.sin(ang * 46)
    + 0.27 * np.sin(ang * 71)
)
edge = np.arccos(np.clip((limit - A[1]) / unit[1], -1, 1))
theta = 0.001 + (1 - time) * edge
sc = interp(ang, theta)
sc = gaussian_filter(sc, (1.0, 1.3), mode=["nearest", "wrap"])
sc = 1 + (sc - 1) * smooth(theta / 0.5)
sc = np.maximum(sc, 0.946)
base = (
    np.stack([np.sin(theta) * np.sin(ang), np.cos(theta), np.sin(theta) * np.cos(ang)], axis=2)
    * sc[:, :, None]
    * unit
)
xx, yy, zz = base.transpose(2, 0, 1)
direction = base / unit**2
direction /= np.linalg.norm(direction, axis=2, keepdims=True)
fade = smooth((yy - 4) / 56)
fr = smooth((zz + 12) / 95) * smooth((yy - 14) / 48)
bump = bell(xx - 5, 57) * bell(zz - 60, 50) * smooth((yy - 24) / 32)
line = xx - 0.42 * zz + 0.1 * yy + 14 * np.sin((zz + yy * 0.46) * 0.031) + 0.09 * xx * zz * 0.057
part = bell(line + 50, 3.2) * fr
lock = line * 0.48 + 1.15 * np.sin(0.175 * line) + 0.75 * np.sin(0.088 * zz + 0.103 * xx)
ridge = (
    np.cos(lock) + 0.54 * np.sin(lock * 1.9 + 0.055 * zz) + 0.4 * np.sin(lock * 0.51 + 0.084 * xx)
)
sweep = yy * 0.70 + 0.25 * zz + 8 * np.sin(ang * 2) + 1.2 * np.sin(yy * 0.31)
strand = np.sin(sweep) + 0.55 * np.sin(1.73 * sweep)
sw = smooth((yy - 18) / 54)
front = bell(ang, 0.97)
rim = smooth(time / 0.14)
groove = ridge * sw + strand * (1 - sw) * 0.45
vol = (
    2.5
    + 1.7 * fade
    + rim * (4.1 * fade + 3.2 * fr + 5.7 * bump + 0.87 * groove * sw + 0.49 * groove)
    - 4.0 * part
)
vol += np.minimum(0, time - 0.025) * 245
vol += bell(xx - 17, 39) * bell(zz - 72, 28) * smooth((yy - 19) / 32) * rim * 3
cap = A + base + direction * vol[:, :, None]
cap[:, :, 0] += 5 * fr * rim
cap[:, :, 2] += 4.8 * fr * rim
tint = np.tile(RGB("272125"), ang.shape + (1,))
light = (
    (ridge * sw + strand * (1 - sw)) * (2 + 2.7 * fade)
    + 3.1 * np.cos(lock * 3.3)
    + 7 * bump
    - 14 * part
    + 2.7 * np.cos(sweep * 3)
    + 2.1 * np.sin(ang * 71)
)
tint += light[:, :, None]
tint = mix(
    tint, "A17761", 0.5 * (1 - fade) * (1 - smooth(time / 0.39)) + 0.21 * (1 - smooth(time / 0.08))
)
grid(cap, tint, False, True)


def save():
    vert = np.vstack([a for a, b, f in parts])
    col = np.vstack([b for a, b, f in parts])
    idx = np.vstack(
        [
            f + offset
            for (a, b, f), offset in zip(parts, np.cumsum([0] + [len(x[0]) for x in parts]))
        ]
    )
    print("Head vertices:", len(vert), "triangles:", len(idx))
    assert len(vert) < 65536 and vert[:, 2].min() > -130
    vert = (vert - [0, 640, -52]) / [171.5, 230, 217]
    assert (
        np.isfinite(vert).all() and np.isfinite(col).all() and np.abs(vert).max() * 20000 < 32767
    )

    def encode(x):
        return base64.b64encode(x.tobytes()).decode()

    obj = dict(
        position=encode(np.round(vert * 20000).astype("<i2")),
        color=encode(col.clip(0, 255).round().astype("u1")),
        indices=encode(idx.astype("<u2")),
    )
    output.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


save()
