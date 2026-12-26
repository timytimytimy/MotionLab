"""Independent native checks over distinct real poses and complete GPU geometry."""

import argparse
import json
import time
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from dip_backend import make_env
from dip_geometry import Blades, Geometry
from dip_rigid import Constraints, Rigid
from mechanics import arms


def run(folder, lib, device):
    torch.set_num_threads(1)
    env = make_env(folder / "decoder.npz")
    env.reset(seed=7)
    s = env.body.session
    m = env.body.m
    b = s.cache["reset"][0]
    geo = Geometry(env, lib, device)
    blades = Blades(env, lib, device)
    rig = Rigid(m, device)
    ct = Constraints(m, rig, device, s.cache["reset"][1])

    def all_terms(q, v):
        p, a, l, r = geo(q)
        mass, bias, _x, _vel = rig.dynamics(p, a, v)
        J, D, ref, bad, _ = ct(q, v, p, a)
        return p, l, r, mass, bias, J, D, ref, bad, blades(p)[0]

    with np.load(folder / "r00-0.npz") as z:
        obs = z["obs"][::5, :271].astype(float)
    obs[:, 3:7] /= np.linalg.norm(obs[:, 3:7], axis=1, keepdims=True)
    # Exercise paths and Jacobians outside the recorded trajectory. These
    # are independent kinematic probes, never replayed as policy samples.
    probes = np.repeat(obs[:1], 17, axis=0)
    for index, yaw in enumerate(np.linspace(-np.pi, np.pi, len(probes))):
        root = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        mj.mju_mulQuat(probes[index, 3:7], root, obs[0, 3:7])
        probes[index, :2] = [0.3 * np.sin(yaw), 0.2 * np.cos(yaw)]
        for sign, side in [(1, "l"), (-1, "r")]:
            elbow = m.joint("elbow_flex_" + side)
            probes[index, elbow.qposadr[0]] = 0.9 + sign * 0.65 * np.sin(yaw)
            probes[index, 136 + elbow.dofadr[0]] = sign * np.cos(yaw)
    obs = np.concatenate([obs, probes])
    q, v = torch.tensor(obs, device=device).split([136, 135], dim=1)
    rows = [t.cpu().numpy() for t in all_terms(q, v)]
    # Compare fused spatial and projected terms to the dense FP64 path,
    # which is independently compared to native MuJoCo below.
    if device == "cuda":
        from dip_batch import Lu
        from dip_curves import Chart
        from dip_sparse import Project

        lu = Lu(lib)
        if lu.project_fn and lu.spatial:
            chart = Chart(s.live.knee, device)
            mask = chart.base.cpu().numpy() != 0
            mask[chart.i.cpu().numpy(), chart.cols.cpu().numpy()] = True
            project = Project(lu.project_fn, mask, device)
            rig.enable_spatial(lu.spatial)
            pose, axis, _, _ = geo(q)
            v = v.contiguous()
            terms, bias, x, _ = rig.dynamics(pose, axis, v, spatial=True)
            M, f, center, _ = rig.dynamics(pose, axis, v)
            P, _, _ = chart.project(q, v)
            h = m.opt.timestep
            mass, A, H = project(rig, terms, P, h)
            for actual, expected in [
                (bias, f),
                (x, center),
                (mass, M),
                (A, P.mT @ M @ P),
                (H, P.mT @ (M + h * torch.diag(rig.damping)) @ P),
            ]:
                torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    # Compare conservative reuse with an independent full search. Adjacent
    # poses are separated by 100 physical steps, a larger motion than in use.
    poses = geo(q, only_pose=True)
    reference = blades(poses.roll(1, 0), save=True)[-1]
    cached = blades(poses, reference)[0]
    np.testing.assert_allclose(cached.cpu().numpy(), rows[-1], rtol=0, atol=1e-12)
    if blades.refresh:
        # Exercise the recursive triangle bound through motion, a reversal
        # and the reset discontinuity. Compare the closest points as well.
        exact = blades(poses)
        reference = None
        for i in [*range(len(q)), *range(len(q) - 1, -1, -1), len(q) - 1, 0]:
            gap, rib, blade, reference = blades(poses[i : i + 1], reference, save=True)
            for current, target in zip((gap, rib, blade), exact, strict=True):
                torch.testing.assert_close(
                    current, target[i : i + 1], rtol=0, atol=1e-12
                )
    d = mj.MjData(m)
    err = []
    for state, (p, l, r, mass, bias, J, D, ref, bad, gaps) in zip(
        obs, zip(*rows), strict=True
    ):
        d.qpos[:] = state[:136]
        d.qvel[:] = state[136:]
        from native_contact import tangent

        tangent(s.cache["reset"][1], d)
        mj.mj_step1(m, d)
        b.routes.apply(m, d)
        L = np.r_[d.actuator_length[b.ids], d.ten_length[s.live.joint.ids]]
        R = np.vstack([arms(m, d, np.eye(m.nv))[b.ids], s.live.joint.matrix(m, d)])
        M = np.empty((135, 135))
        mj.mj_fullM(m, M, d.qM)
        j = np.empty((d.nefc, m.nv))
        mj.mju_sparse2dense(j, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
        G = np.array(s.live.knee.surface.probe(d.qpos)) * 0.001
        if bad:
            raise ValueError("out of scope contact")
        err.append(
            [
                abs(p[:, 0] - d.xpos).max(),
                abs(l - L).max(),
                abs(r - R).max(),
                abs(mass - M).max(),
                abs(bias - d.qfrc_bias).max(),
                abs((J.T * D) @ J - (j.T * d.efc_D) @ j).max(),
                abs((J.T * D) @ ref - (j.T * d.efc_D) @ d.efc_aref).max(),
                abs(gaps - G).max(),
            ]
        )
    peak = np.max(err, 0)
    print(
        json.dumps(
            dict(
                zip(
                    [
                        "body",
                        "length",
                        "arms",
                        "mass",
                        "bias",
                        "stiffness",
                        "force",
                        "gap",
                    ],
                    peak.tolist(),
                    strict=True,
                )
            )
        ),
        flush=True,
    )
    if not np.all(peak < [1e-11, 1e-9, 1e-9, 1e-10, 1e-9, 1e-7, 1e-7, 1e-10]):
        raise ValueError("geometry mismatch")
    if device == "cuda":
        for n in [256, 1024]:
            index = torch.arange(n, device=device) % len(q)
            Q, V = q[index], v[index]
            all_terms(Q, V)
            torch.cuda.synchronize()
            start = time.monotonic()
            for _ in range(20):
                all_terms(Q, V)
            torch.cuda.synchronize()
            print(n, 20 * n / (time.monotonic() - start), flush=True)
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("lib", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a = p.parse_args()
    run(a.folder, a.lib, a.device)
