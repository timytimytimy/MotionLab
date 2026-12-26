"""Source-coordinate kinematic fixture. Never step its extra wrist hinges unconstrained."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import opensim as os
from joint_source import (
    armature,
    checked,
    couple,
    error,
    host,
    local,
    model,
    tangent,
    transform,
)
from lumbar_chart import restore_chart
from mechanics import independent, project
from side_check import correct
from trunk_frames import variant


def spline(elem, sign=1.0):
    s = os.SimmSpline()
    for x, y in zip(
        *[np.fromstring(elem.findtext(".//" + n), sep=" ") for n in ("x", "y")],
        strict=True,
    ):
        s.addPoint(float(x), sign * float(y))
    return s


class Exact:
    def __init__(
        self,
        folder,
        shaft=False,
        *,
        free_shoulders=False,
        probe_hook=None,
        biceps_skip=(),
        external_joint=None,
    ):
        arm, leg = [ET.parse(checked(folder, g)) for g in ("arm", "leg")]
        self.curves = {}

        def add(spec):
            if free_shoulders:
                from body_variant import release

                release(spec, preserve_chart=free_shoulders == "chart")
            for side in "rl":
                suffix = "_" + side
                reflect = (
                    np.array([1.0, 1.0, 1.0])
                    if side == "r"
                    else np.array([-1.0, -1.0, 1.0])
                )
                for name, src in [
                    ("deviation", "wrist_hand_r1"),
                    ("flexion", "wrist_hand_r3"),
                ]:
                    axis = arm.find(f".//TransformAxis[coordinates='{name}']")
                    new = arm.find(f".//TransformAxis[coordinates='{src}']")
                    joint = spec.joint(name + suffix)
                    joint.axis = reflect * np.fromstring(axis.findtext("axis"), sep=" ")
                    spec.body("capitate" + suffix).add_joint(
                        name=src + suffix,
                        range=np.fromstring(
                            arm.find(
                                f".//CoordinateCouplerConstraint[@name='{src}_con']"
                            ).findtext(".//y"),
                            sep=" ",
                        )[[0, -1]],
                        type=mj.mjtJoint.mjJNT_HINGE,
                        axis=reflect * np.fromstring(new.findtext("axis"), sep=" "),
                    )
                    self.curves[name + suffix] = (name + suffix, spline(axis))
                    self.curves[src + suffix] = (
                        name + suffix,
                        spline(
                            arm.find(
                                f".//CoordinateCouplerConstraint[@name='{src}_con']"
                            )
                        ),
                    )
                tib = leg.find(f".//CustomJoint[@name='walker_knee{suffix}']")
                for n in ("rotation2", "rotation3", "translation1", "translation2"):
                    # Reflected axial vs polar vectors in the paired host frames.
                    sign = (
                        -1.0
                        if side == "l" and n in ("rotation3", "translation2")
                        else 1.0
                    )
                    self.curves["knee_angle_" + n + suffix] = (
                        "knee_angle" + suffix,
                        spline(tib.find(f".//TransformAxis[@name='{n}']"), sign),
                    )
                k = leg.find(f".//CustomJoint[@name='patellofemoral{suffix}']")
                p = np.fromstring(
                    k.find("frames/PhysicalOffsetFrame/translation").text, sep=" "
                )
                p[2] += float(
                    k.find(".//TransformAxis[@name='translation3']//value").text
                )
                np.testing.assert_allclose(
                    p, spec.body("patella" + suffix).pos, atol=1e-10
                )
                for n in ("rotation1", "translation1", "translation2"):
                    self.curves["knee_angle_beta_" + n + suffix] = (
                        "knee_angle" + suffix,
                        spline(k.find(f".//TransformAxis[@name='{n}']")),
                    )

            if probe_hook is not None:
                probe_hook(spec)

        self.m = variant(folder, shaft=shaft, spec_hook=add, biceps_skip=biceps_skip)
        correct(self.m)
        restore_chart(self.m, folder)
        self.names = [
            self.m.joint(i).name
            for i in independent(self.m)
            if self.m.joint(i).name != external_joint
            and not self.m.joint(i).name.startswith("wrist_hand_")
        ]
        import os as env

        if probe_hook and env.getenv("MOTIONLAB_KNEE_2023"):
            from high_knee import install

            install(self, env.environ["MOTIONLAB_KNEE_2023"])
        self.source_ranges = {n: self.m.joint(n).range.copy() for n in self.names}
        if len(self.names) != (84 if free_shoulders else 74):
            raise ValueError("chart")

    def forward(self, d, q):
        m = self.m
        for n in self.names:
            d.joint(n).qpos[0] = q.get(n, 0.0)
        B = project(m, d)
        columns = [m.joint(i).name for i in independent(m)]
        B = B[:, [columns.index(n) for n in self.names]]
        for k, (master, f) in self.curves.items():
            x = os.Vector(1, float(q.get(master, 0.0)))
            d.joint(k).qpos[0] = f.calcValue(x)
            row = m.joint(k).dofadr[0]
            B[row, :] = 0
            B[row, self.names.index(master)] = f.calcDerivative([0], x)
        mj.mj_forward(m, d)
        return B


def joint_test(folder, g):
    o, s = armature(folder, "leg" if g == "tibia" else g)
    base = model(folder)
    ex = Exact(folder)
    models = [base, ex.m]
    datas = [mj.MjData(m) for m in models]
    rng = np.random.default_rng(108)
    for side in "rl":
        suffix = "_" + side
        if g == "arm":
            keys = ["deviation", "flexion"]
            poses = (
                [(0, v) for v in np.linspace(-0.78, 0.78, 41)]
                + [(v, 0) for v in np.linspace(-0.174, 0.436, 41)]
                + list(rng.uniform([-0.17, -0.77], [0.43, 0.77], (50, 2)))
            )
            parent, child = "radius", "capitate"
            src = ["radius", "hand"]
        else:
            keys = ["knee_angle"]
            poses = [(q,) for q in np.linspace(0, 2.09439, 121)]
            parent, child = "femur", ("tibia" if g == "tibia" else "patella")
            src = [parent + suffix, child + suffix]
        S = np.diag([1, 1, -1 if g == "arm" and side == "l" else 1])

        def reference(q):
            for n, x in zip(keys, q):
                o.getCoordinateSet().get(n if g == "arm" else n + suffix).setValue(
                    s, float(x), False
                )
            couple(o, s)
            y, R = local(*[transform(o.getBodySet().get(b), s) for b in src])
            return S @ y, S @ R @ S

        for q in poses:
            ref = reference(q)
            h = 1e-6
            derivatives = np.stack(
                [
                    tangent(reference(q - v * h), reference(q + v * h), h)
                    for v in np.eye(len(q))
                ],
                axis=1,
            )
            angles = dict(zip([k + suffix for k in keys], q))
            for idx, (m, d) in enumerate(zip(models, datas)):
                if idx:
                    B = ex.forward(d, angles)
                    names = ex.names
                else:
                    for n, v in angles.items():
                        d.joint(n).qpos[0] = v
                    B = project(m, d)
                    names = [m.joint(j).name for j in independent(m)]
                root = host(d, parent + suffix)
                target = local(root, host(d, child + suffix))
                J = np.zeros((6, m.nv))
                mj.mj_jacBody(m, d, J[:3], J[3:], m.body(child + suffix).id)
                jac = J @ B[:, [names.index(n) for n in angles]]
                jac = np.vstack([root[1].T @ a for a in np.vsplit(jac, 2)])
                # Six basis loads, unit N and unit Nm, plus one explicit test wrench.
                delta = jac - derivatives
                yield dict(
                    group=g,
                    side=side,
                    q=list(q),
                    mode="exact" if idx else "host",
                    error=error(target, ref),
                    linear_mm=1000 * np.max(np.linalg.norm(delta[:3], axis=0)),
                    angular=np.max(np.linalg.norm(delta[3:], axis=0)),
                    torque_Nm=max(abs(np.array([0, 100, 0, 1, 0, 0]) @ delta)),
                )


if __name__ == "__main__":
    for g in ("arm", "leg", "tibia"):
        for r in joint_test(Path(sys.argv[1]), g):
            print(json.dumps(r), flush=True)
