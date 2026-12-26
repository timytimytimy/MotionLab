"""Private 40 mm replay. Instrument one unforced search rollout, never train."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import mujoco as mj
import numpy as np
import recovery_pair
from balance_review import load
from body_rollout import arms
from bridge_movie import render
from bridge_pair import RightLeg
from dip_movie import font
from PIL import Image, ImageDraw
from recovery_review import check
from recovery_states import kinematics
from squat_view import BG, GREY, TEAL, WHITE

BOOK = Path(__file__).resolve().parents[1] / "handbook"
AXES = (
    "T12_L1_FE",
    "flex_extension",
    "hip_flexion_r",
    "knee_angle_r",
    "ankle_angle_r",
    "hip_flexion_l",
    "knee_angle_l",
    "ankle_angle_l",
)


class WindowForces(RightLeg):
    """Muscle contributions on simulator axes, not inverse-dynamics net moments."""

    def __init__(self, body, *, joint_loads=False):
        super().__init__(body)
        live = body.session.live
        self.names = tuple(body.session.names)
        order = tuple(self.muscle.case.names) + tuple(live.joint.forces)
        if self.names != order or len(set(order)) != 438:
            raise ValueError("muscle order")
        self.cols = [self.knee.ids[body.m.joint(n).dofadr[0]] for n in AXES]
        self.extra = None
        self.window = []
        self.records = []
        if hasattr(live.joint, "force_observer"):
            raise ValueError("an observer is already attached")
        self.joints = None
        if joint_loads:
            from dip_joint_loads import JointLoads

            self.joints = JointLoads(self)
        live.joint.force_observer = self.observe_extra

    def observe_extra(self, joint, force, matrix):
        if self.extra is not None:
            raise ValueError("unpaired shoulder force")
        self.extra = force.copy(), matrix.copy()

    def measure(self, m, d):
        if self.extra is None:
            raise ValueError("missing shoulder force")
        extra, shoulder = self.extra
        self.extra = None
        force = np.concatenate((self.tension, extra))
        base = arms(m, d, np.eye(m.nv))[self.muscle.ids]
        matrix = np.vstack((base, shoulder))
        # Snapshot the applied muscle vector before contact and the zero test load.
        applied = d.qfrc_applied.copy()
        if force.shape != (438,) or not np.isfinite(force).all():
            raise ValueError("invalid fiber sample")
        np.testing.assert_allclose(matrix.T @ force, applied, atol=1e-7, rtol=0)
        if self.joints is not None:
            self.joints.before(m, d, force)
        # Runs the real solver exactly once. P now holds this substep's knee chart.
        super().measure(m, d)
        projection = self.knee.P[:, self.cols]
        tau = (matrix @ projection) * force[:, None]
        error = np.max(np.abs(tau.sum(0) - projection.T @ applied))
        if not np.isfinite(error) or error > 1e-7:
            raise ValueError("unbalanced muscle moment")
        if self.joints is not None:
            self.joints.after(m, d, self.knee.P, applied, projection)
        self.window.append((force, tau, error))

    def finish(self, obs):
        if len(self.window) != self.b.session.live.repeat:
            raise ValueError("incomplete force window")
        if self.joints is not None:
            self.joints.finish(self.b.session.live.repeat)
        super().finish(obs)
        forces, moments, errors = zip(*self.window, strict=True)
        self.records.append((np.mean(forces, 0), np.mean(moments, 0), max(errors)))
        self.window.clear()


def capture(source, original, out, ms, *, joint_loads=False):
    key = f"dip-original-{ms}-0"
    out.mkdir(parents=True, exist_ok=False)
    # The reference is read only for verification. It is never passed to Dip.
    with np.load(original / f"warm-dip-{ms}.npz") as ref:
        expected = ref["obs"].copy()
    captured = []

    def attach(body):
        probe = WindowForces(body, joint_loads=joint_loads)
        captured.append(probe)
        return probe

    with patch.object(recovery_pair, "RightLeg", attach):
        recovery_pair.run(source, out, "dip", ms, 0, "original")
    (probe,) = captured
    record = load(out, key)
    loads = load(out, "loads-" + key)
    if not record["valid_end"] or not record["success"]:
        raise ValueError("retain the failed replay, do not render it as recovered")
    with np.load(out / (key + ".npz")) as z:
        obs = z["obs"]
        np.testing.assert_array_equal(z["names"], probe.names)
    np.testing.assert_array_equal(obs, expected)
    prior, _ = recovery_pair.fixture(source, "dip")
    env = recovery_pair.Dip(prior, ms)
    try:
        env.reset(seed=7)
        poses = kinematics(env, obs)
    finally:
        env.close()
    check(key, record, loads, dict(record, trace=poses))
    reference = load(BOOK / "cpu-v149", f"warm-dip-{ms}")
    support = np.array(record["trace"])
    old = np.array(reference["trace"])
    np.testing.assert_array_equal(support[:, [0, 20, 25]], old[:, [0, 7, 8]])
    np.testing.assert_allclose(support[:, 1], old[:, 1], atol=0.001, rtol=0)
    forces, moments, errors = map(np.asarray, zip(*probe.records, strict=True))
    n = len(old)
    if (
        obs.shape != (n + 1, 1154)
        or forces.shape != (n, 438)
        or moments.shape != (n, 438, len(AXES))
        or not np.isfinite(obs).all()
        or np.any((obs[:, 271:1147] < 0) | (obs[:, 271:1147] > 1))
        or forces.min() < -1e-7
    ):
        raise ValueError("incomplete or invalid muscle data")
    selected = np.array(loads["trace"])
    np.testing.assert_allclose(
        moments.sum(1)[:, 2:5], selected[:, 1:4], rtol=0, atol=1e-7
    )
    for j, (i, axis) in enumerate(probe.ids):
        np.testing.assert_allclose(
            np.column_stack((forces[:, i], moments[:, i, 2 + axis], obs[1:, 271 + i])),
            selected[:, 4 + 3 * j : 7 + 3 * j],
            rtol=0,
            atol=1e-7,
        )
    joint_data = probe.joints.export(support, moments) if joint_loads else {}
    np.savez_compressed(
        out / "verified.npz",
        names=probe.names,
        axes=AXES,
        ms=ms,
        pose=np.array(poses)[1:],
        qpos=obs[1:, :136],
        activation=obs[1:, 271:709],
        excitation=obs[1:, 709:1147],
        tension_N=forces,
        muscle_Nm=moments,
        error_Nm=errors,
        support=support,
        **joint_data,
    )
    if joint_loads:
        # Export a small local display file only after all whole-episode checks.
        parts = [
            moments.sum(1),
            joint_data["passive_Nm"],
            joint_data["internal_constraint_Nm"],
            joint_data["surface_Nm"],
            joint_data["armature_Nm"],
            joint_data["net_Nm"],
        ]
        summary = {
            "format": "motionlab-dip-155",
            "ms": ms,
            "axes": AXES,
            "cuts": joint_data["cuts"],
            "windows": [
                {
                    "ms": int(x[0]),
                    "drop": x[1],
                    "hold": int(x[25]) * 10,
                    "right": x[10] + x[12],
                    "left": x[11] + x[13],
                    "moments": np.column_stack([part[i] for part in parts]).tolist(),
                    "reaction": joint_data["reaction_estimate_N"][i].tolist(),
                    "groups": selected[i, 4:16].reshape(4, 3).tolist(),
                    "error": joint_data["closure_peak"][i],
                }
                for i, x in enumerate(support)
            ],
        }
        (out / "joint_windows.json").write_text(json.dumps(summary, allow_nan=False))


def frames(folder, scene, muscles, indices=None):
    with np.load(folder / "verified.npz") as z:
        np.testing.assert_array_equal(muscles, z["names"][:416])
        np.testing.assert_array_equal(z["axes"], AXES)
        q, a, p = z["qpos"], z["activation"], z["pose"]
        support, tension, tau = z["support"], z["tension_N"], z["muscle_Nm"]
        err = z["error_Nm"]
        names = z["names"].tolist()
        net = z["net_Nm"] if "net_Nm" in z else None
        if net is not None:
            knee_id = z["cuts"].tolist().index("tibia_r")
            reaction = z["reaction_estimate_N"][:, knee_id]
            closure = z["closure_peak"]
    groups = [
        ("glmax2_r", "臀大肌第 2 束", 2),
        ("vaslat_r", "股外侧肌", 3),
        ("semimem_r", "半膜肌", 3),
        ("soleus_r", "比目鱼肌", 4),
    ]
    for step in indices or range(1, len(q) + 1):
        if not 1 <= step <= len(q):
            raise ValueError("preview index")
        i = step - 1
        scene.d.qpos[:] = q[i]
        mj.mj_kinematics(scene.m, scene.d)
        mj.mj_comPos(scene.m, scene.d)
        center = scene.d.subtree_com[1].copy()
        frame = Image.new("RGB", (1600, 1000), BG)
        image = scene.render(q[i], a[i, :416], center, [], 23)
        frame.paste(image.crop((66, 0, 624, 784)), (20, 99))
        draw = ImageDraw.Draw(frame)

        def label(x, y, value, size=23, color=WHITE, draw=draw):
            draw.text((x, y), value, font=font(size), fill=color, anchor="lm")

        label(42, 53, "40 mm 徒手蹲起    /    原搜索策略    ·    无推力", 33)
        label(1050, 53, f"{step * 10} / {len(q) * 10} ms   ·   ¼ 倍速", 27, TEAL)
        r = support[i]
        label(620, 128, f"下降  {r[1]:.2f} mm     躯干相对初始角  {p[i, 4]:.2f}°")
        label(620, 176, f"右膝  {p[i, 9]:.2f}°     连续稳定  {r[25] * 10:.0f} / 500 ms")
        label(620, 224, f"竖直反力    左足  {r[11]+r[13]:.1f} N     右足  {r[10]+r[12]:.1f} N")
        caption = "肌肉合力矩" if net is None else "肌肉合力矩   /   刚体净矩"
        label(620, 305, f"{caption}    ·    N·m", 27, TEAL)
        for j, title in enumerate(("T12/L1", "腰椎坐标", "右髋", "右膝", "右踝")):
            x = 620 + j * 185
            label(x, 362, title, 22, GREY)
            label(x, 409, f"{tau[i, :, j].sum():+.2f}", 30)
            if net is not None:
                label(x, 448, f"{net[i, j]:+.2f}", 24, TEAL)
        label(620, 492, "右侧肌束               激活              张力              轴贡献", 25, TEAL)
        for j, (key, title, axis) in enumerate(groups):
            ix = names.index(key)
            y = 550 + j * 58
            label(620, y, title)
            label(845, y, f"{100*a[i, ix]:.2f}%")
            label(1030, y, f"{tension[i, ix]:.1f} N")
            joint = ("髋", "膝", "踝")[axis - 2]
            label(1230, y, f"{joint}  {tau[i, ix, axis]:+.2f} N·m")
        label(620, 804, f"力矩核对误差  {err[i]:.2e} N·m    竖直动量残差  {r[19]:+.5f} N·s", 20, GREY)
        if net is None:
            label(620, 857, "未独立计算完整关节净矩、关节反力及腰椎剪切力", 21, GREY)
        else:
            estimate = np.linalg.norm(reaction[i])
            label(620, 849, f"右膝切面反力估计  {estimate:.1f} N    ·    平衡残差峰值  {closure[i]:.2e}", 21, TEAL)
            label(620, 886, "窗均反力向量的模，含未分离组织，不能解释为骨面接触力", 19, GREY)
        label(42, 937, "仿真估计    ·    激活取窗末，力与力矩取 10 ms 均值    ·    着色显示 416 路，力矩汇总 438 路", 22, GREY)
        yield frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CPU 151 folder with cross/")
    parser.add_argument("original", type=Path, help="CPU 149 warm-dip archives")
    parser.add_argument("out", type=Path, help="new private folder")
    parser.add_argument("--ms", type=float, choices=(0.25, 0.5), default=0.5)
    parser.add_argument(
        "--joint-loads", action="store_true", help="also cross-check rigid body loads"
    )
    args = parser.parse_args()
    capture(
        args.source, args.original, args.out, args.ms, joint_loads=args.joint_loads
    )
    render(args.out, args.out / "lowest.png", 47, frames)
    render(args.out, args.out / "squat.mp4", None, frames)
