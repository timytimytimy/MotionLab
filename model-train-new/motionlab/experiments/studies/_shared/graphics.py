"""CPU rendering for recorded MuJoCo states. No control, integration, or learned weights."""

import ctypes as ct
import itertools
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from motionlab.body.physics import mj

RASTER = Path(__file__).with_name("raster.c")
GRID = "#294052"
BG = "#091420"
WHITE = "#edf4f8"
GREY = "#91a9bd"
TEAL = "#4fe5c3"
GOLD = "#f9b663"
PINK = "#ff8871"
BLUE = "#84acff"
FONT = os.environ.get("MOTIONLAB_FONT") or next(
    (
        name
        for name in (
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        )
        if Path(name).is_file()
    ),
    "NotoSansCJK-Regular.ttc",
)


@lru_cache(None)
def font(size):
    return ImageFont.truetype(FONT, size)


def text(draw, x, y, s, size=20, col=WHITE, anchor="la"):
    draw.text((x, y), s, font=font(size), anchor=anchor, fill=col)


def ptr(x):
    return ct.c_void_p(x.ctypes.data)


class Scene:
    elevation = 0.17

    def __init__(self, m, lib):
        self.m = m
        self.d = mj.MjData(m)
        muscles = [m.actuator(i).name for i in range(m.nu)]
        self.lib = lib
        self.geoms = []
        for i in np.flatnonzero(m.geom_type == mj.mjtGeom.mjGEOM_MESH):
            j = m.geom_dataid[i]
            if m.mesh_vertnum[j] != m.mesh_normalnum[j]:
                raise ValueError("mesh normals")
            self.geoms.append(
                (
                    i,
                    int(m.mesh_vertnum[j]),
                    int(m.mesh_facenum[j]),
                    ptr(m.mesh_vert[m.mesh_vertadr[j] :]),
                    ptr(m.mesh_normal[m.mesh_normaladr[j] :]),
                    ptr(m.mesh_face[m.mesh_faceadr[j] :]),
                )
            )
        self.tendons = [m.actuator(n).trnid[0] for n in muscles]
        self.radius = np.array(
            [
                0.012
                if n.startswith(
                    ("vas", "gas", "glmax", "soleus", "semim", "bflh", "recfem")
                )
                else 0.004
                for n in muscles
            ]
        )
        # C renders one geom at a time, so a single vertex buffer can be reused.
        n = max((geom[1] for geom in self.geoms), default=0)
        self.tmp = np.empty((n, 3), np.float32)
        self.light = np.empty(n, np.float32)
        self.lib.mesh.restype = self.lib.paths.restype = None

    def camera(self, az):
        a = np.deg2rad(az)
        e = self.elevation
        c, s = np.cos(a), np.sin(a)
        self.R = self.scale * np.array(
            [
                [c, s, 0],
                [s * np.sin(e), -c * np.sin(e), -np.cos(e)],
                [s * np.cos(e), -c * np.cos(e), np.sin(e)],
            ]
        )

    def xy(self, p):
        return tuple((self.R @ p + self.origin)[:2])

    def render(self, act, com, az):
        self.camera(az)
        d = self.d
        screen = Image.new("RGB", self.size, BG)
        g = ImageDraw.Draw(screen)
        for k in np.arange(-1.2, 1.201, 0.2):
            for flip in [True, False]:
                g.line(
                    [self.xy([k, v, 0] if flip else [v, k, 0]) for v in [-1.2, 1.2]],
                    fill="#183348",
                )
        w, h = (2 * v for v in self.size)
        arr = np.array(screen.resize((w, h)))
        z = np.full((h, w), -1e6, np.float32)
        R = 2 * self.R
        mats = R @ d.geom_xmat.reshape(-1, 3, 3)
        trans = np.ascontiguousarray(d.geom_xpos @ R.T + 2 * self.origin)
        for i, nv, nf, p, n, f in self.geoms:
            self.lib.mesh(
                w,
                h,
                ptr(arr),
                ptr(z),
                nv,
                nf,
                p,
                n,
                f,
                ptr(mats[i]),
                ptr(trans[i]),
                ct.c_double(2 * self.scale),
                ptr(self.tmp),
                ptr(self.light),
            )
        pos = d.wrap_xpos.reshape(-1, 3) @ R.T + 2 * self.origin
        segments = []
        colors = []
        for idx, t in enumerate(self.tendons):
            j = d.ten_wrapadr[t]
            path = pos[j : j + d.ten_wrapnum[t]]
            for a, b in itertools.pairwise(path):
                segments.append((a, b))
                colors.append((2 * self.scale * self.radius[idx], np.sqrt(act[idx])))
        lines = np.array(segments, np.float32)
        scores = np.array(colors, np.float32)
        self.lib.paths(w, h, ptr(arr), ptr(z), len(lines), ptr(lines), ptr(scores))
        screen = Image.fromarray(arr).resize(self.size, Image.Resampling.LANCZOS)
        g = ImageDraw.Draw(screen)
        x, y = self.xy(com)
        _, v = self.xy([com[0], com[1], 0])
        for y0 in np.arange(y, v, 12):
            g.line((x, y0, x, y0 + 5), fill=GOLD, width=2)
        g.ellipse((x - 9, y - 9, x + 9, y + 9), fill=BG, outline=GOLD, width=3)
        g.ellipse((x - 3, y - 3, x + 3, y + 3), fill=GOLD)
        g.line((x + 9, y, x + 56, y), fill=GOLD, width=2)
        text(g, x + 63, y, "COM", 17, GOLD, "lm")
        return screen


def cameras(scene, runs, indices):
    """Fit both cameras once, including hands and the COM callout in failed attempts."""
    m, d = scene.m, scene.d
    low = np.zeros(2)
    high = np.zeros(2)
    com = np.zeros(2)
    for run in runs:
        for i in indices:
            d.qpos[:] = run.states[min(i, run.n), : m.nq]
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            low = np.minimum(low, d.xipos[:, :2].min(0) - 0.07)
            high = np.maximum(high, d.xipos[:, :2].max(0) + 0.07)
            com = np.maximum(com, d.subtree_com[1, :2])
    scene.size = (250, 520)
    scene.scale = min(264.0, 246 / (high - low).max(), 138 / (com - low).max())
    return np.clip(
        125,
        2 - low * scene.scale,
        np.minimum(248 - high * scene.scale, 140 - com * scene.scale),
    )


def views(scene, state, origins):
    """Use fixed world-space cameras. The state is read only for mesh placement."""
    m, d = scene.m, scene.d
    pose = state[: m.nq]
    d.qpos[:] = pose
    mj.mj_fwdPosition(m, d)
    com = d.subtree_com[1].copy()
    image = Image.new("RGB", (500, 520), BG)
    for x, az in ((0, 0), (250, 90)):
        scene.origin = np.array([origins[x // 250], 250 + 0.87 * scene.scale, 0.0])
        image.paste(scene.render(state[-m.nu :].clip(0, 1), com, az), (x, 0))
    return image


def video(path, frames, *, width=1600):
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{width}x1000",
        "-r",
        "25",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for frame in frames:
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg")
