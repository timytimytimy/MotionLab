"""S001 repetition 1, retrospective Newton-Euler estimates. No policy labels."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from ground_trial import split, trial, unit
from plate_pair import from_trial
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation
from squat_center import compare
from squat_replay import external

KEY = "s001_20220513_squat_2"
MASS = 69.86
G = 9.81
DT = 1 / 250
# Female mass %, COM %, transverse/transverse/longitudinal radii %. See CPU 143.
# The two transverse moments are averaged (axisymmetric approximation).
TABLE = {
    "torso": (42.57, 49.64, 30.7, 29.2, 14.7),
    "head": (6.68, 48.41, 27.1, 29.5, 26.1),
    "arm": (2.55, 57.54, 27.8, 26, 14.8),
    "forearm": (1.38, 45.59, 26.1, 25.7, 9.4),
    "hand": (0.56, 34.27, 24.4, 20.8, 15.4),
    "thigh": (14.78, 36.12, 36.9, 36.4, 16.2),
    "shank": (4.81, 43.52, 26.7, 26.3, 9.2),
    "foot": (1.29, 40.14, 29.9, 27.9, 13.9),
}
TOTAL = sum(v[0] * (1 if n in ("torso", "head") else 2) for n, v in TABLE.items())
GRAVITY = np.array([0.0, 0.0, -G])


def read(folder):
    data = trial(folder / "s001_20220513" / (KEY + ".c3d"), whole=True)
    points, offset, basis, origin, ids, plates, _, _ = from_trial(data)
    intervals = list(split(points))
    lo, k, hi = intervals[0]
    if [i + offset for i in (lo, k, hi)] != [1577, 1816, 2041]:
        raise ValueError("unexpected rep")
    c = data[4]
    labels = [
        s.strip().removeprefix("QTMMod_")
        for s in c["parameters"]["POINT"]["LABELS"]["value"]
    ]
    p = c["data"]["points"][:3].T / 1000
    missing = (c["data"]["meta_points"]["residuals"][0].T < 0) | np.all(p == 0, axis=2)
    markers = {
        name: (p[:, i] - origin) @ basis.T
        for i, name in enumerate(labels)
        if not missing[:, i].any() and np.isfinite(p[:, i]).all()
    }
    zero = np.zeros((len(points), 1, 3))
    fm = [external(plates[i], basis, origin, zero) for i in ids]
    forces = np.stack([f for f, _ in fm], axis=1)
    moments = np.stack([m[:, 0] for _, m in fm], axis=1)
    return markers, forces, moments, intervals, offset


def filt(x, hz):
    return sosfiltfilt(butter(4, hz, fs=250, output="sos"), x, axis=0)


def at_force(x):
    # Eight analog samples at 0..3.5 ms. Compare at the mean time 1.75 ms.
    return (9 * x[:-1] + 7 * x[1:]) / 16


def hips(p, cluster):
    def pair(name):
        return (p["pelvis_l_" + name] + p["pelvis_r_" + name]) / 2

    a = pair("asis")
    d = a - pair("psis")
    width = p["pelvis_l_asis"] - p["pelvis_r_asis"]
    y = unit(width)
    z = unit(np.cross(d, y))
    x = np.cross(y, z)
    if np.min(z[:, 2]) <= 0:
        raise ValueError("pelvic axes")
    pw, pd = [np.linalg.norm(q[:50].mean(0)) for q in (width, d)]
    center = a - (0.24 * pd + 0.0099) * x - (0.30 * pw + 0.0109) * z
    estimates = np.stack(
        [center + i * (0.33 * pw + 0.0073) * y for i in [1, -1]], axis=1
    )
    P = np.stack([v for n, v in p.items() if n.startswith("pelvis_")], axis=1)
    if P.shape[1] != 9:
        raise ValueError("pelvic markers")
    mean = P.mean(1, keepdims=True)
    ref = (P - mean)[:50].mean(0)
    U, sv, V = np.linalg.svd((P - mean).transpose(0, 2, 1) @ ref)
    if np.min(sv[:, 1]) < 1e-9:
        raise ValueError("singular fit")
    U[:, :, -1] *= np.linalg.det(U @ V)[:, None]
    R = (U @ V).transpose(0, 2, 1)
    err = np.linalg.norm(P - mean - ref @ R, axis=2)
    rigid = mean + (estimates - mean)[:50].mean(0) @ R
    return (rigid if cluster else estimates), err, pw, pd


def segment(a, b, guide, name):
    m, c, r1, r2, rz = TABLE[name]
    axis = unit(b - a)
    x = unit(np.cross(guide, axis))
    Q = np.stack([x, np.cross(axis, x), axis], axis=2)
    length = np.linalg.norm(b - a, axis=1)
    L = length[:50].mean()
    mass = MASS * m / TOTAL
    # Keep inertial parameters constant. COM interpolates the two measured endpoints.
    pos = a + (c / 100) * (b - a)
    r = (r1 * r1 + r2 * r2) / 2
    diag = mass * (L / 100) ** 2 * np.array([r, r, rz * rz])
    return mass, pos, Q, diag, length


def body(p, cluster, intervals, functional, thigh_knee):
    hip, err, pw, pd = hips(p, cluster)
    check = {}
    if functional:
        hip, knees, check = compare(p, hip, intervals)
    mid = hip.mean(1)
    C = p["trunk_c7"]
    S = p["trunk_l_acro"] - p["trunk_r_acro"]
    seg = {
        "torso": segment(C, mid, S, "torso"),
        "head": segment(p["head_top"], C, p["head_l"] - p["head_r"], "head"),
    }
    joints = {}
    for i, s in enumerate("lr"):

        def get(n, s=s):
            return p[s + "_" + n]

        def pair(n, get=get):
            a, b = get(n + "_lat"), get(n + "_med")
            return (a + b) / 2, a - b

        K, kg = pair("knee")
        if thigh_knee:
            K = knees[:, i]
        A, ag = pair("ank")
        E, eg = pair("elb")
        W, wg = pair("wri")
        H = hip[:, i]
        joints[s] = [A, K, H]
        for name, u, v, g in [
            ("arm", p["trunk_" + s + "_acro"], E, eg),
            ("forearm", E, W, wg),
            ("hand", W, get("hand"), wg),
            ("thigh", H, K, kg),
            ("shank", K, A, ag),
            (
                "foot",
                get("foot_heel"),
                get("foot_toe"),
                get("foot_m5") - get("foot_m1"),
            ),
        ]:
            seg[s + "_" + name] = segment(u, v, g, name)
    np.testing.assert_allclose(
        sum(v[0] for v in seg.values()), MASS, rtol=0, atol=1e-10
    )
    return seg, joints, err, pw, pd, check


def terms(m, pos, Q, diag):
    acc = np.gradient(np.gradient(pos, DT, axis=0), DT, axis=0)
    # Spatial angular velocity at each interval midpoint and dH_COM/dt.
    w = Rotation.from_matrix(Q[1:] @ Q[:-1].transpose(0, 2, 1)).as_rotvec() / DT
    omega = (np.vstack([w[0], w]) + np.vstack([w, w[-1]])) / 2
    I = (Q * diag) @ Q.transpose(0, 2, 1)
    H = (I @ omega[:, :, None])[:, :, 0]
    spin = np.gradient(H, DT, axis=0)
    F = m * (acc - GRAVITY)
    return F, spin + np.cross(pos, F), spin


def leg(joints, loads, force, moment):
    # Net proximal action on the distal chain. Origin sum and independent recursion.
    f, t = -force, -moment
    prev = np.zeros_like(force)
    recursive = -moment
    out = []
    for joint, (F, T, c, spin) in zip(joints, loads, strict=True):
        recursive = (
            recursive + np.cross(prev - joint, f) + spin + np.cross(c - joint, F)
        )
        f = f + F
        t = t + T
        tau = t - np.cross(joint, f)
        np.testing.assert_allclose(tau, recursive, atol=1e-9, rtol=0)
        out.append((f, tau))
        prev = joint
    return out


def solve(data, hz=6, cluster=True, functional=False, thigh_knee=False):
    if thigh_knee and not functional:
        raise ValueError("require center calibration")
    markers, forces, moments, intervals, offset = data
    lo, k, hi = intervals[0]
    p = {n: filt(v, hz) for n, v in markers.items()}
    segments, joints, err, pw, pd, check = body(
        p, cluster, intervals, functional, thigh_knee
    )
    w = slice(lo, hi)
    F = filt(forces, hz)[:-1]
    M = filt(moments, hz)[:-1]
    loads = {}
    com = 0
    lengths = {}
    for n, (m, pos, Q, diag, L) in segments.items():
        force, _moment, spin = terms(m, pos, Q, diag)
        # Translate at the force sample epoch to preserve the moment identity.
        c = at_force(pos)
        f = at_force(force)
        spin = at_force(spin)
        loads[n] = f, spin + np.cross(c, f), c, spin
        com = com + m * c / MASS
        lengths[n] = [float(L[:50].mean()), float(abs(L[w] - L[:50].mean()).max())]
    residual = sum(row[0] for row in loads.values()) - F.sum(1)
    torque = sum(row[1] for row in loads.values()) - M.sum(1) - np.cross(com, residual)
    # Verify linear balance from a second derivative of the aggregate COM.
    acc = np.gradient(np.gradient(com, DT, axis=0), DT, axis=0)
    np.testing.assert_allclose(
        residual[w], (MASS * (acc - GRAVITY) - F.sum(1))[w], atol=1e-7, rtol=0
    )
    # Recompute the whole-body moment directly at COM instead of the origin.
    direct = sum(spin + np.cross(c - com, f) for f, _, c, spin in loads.values()) - (
        M - np.cross(com[:, None], F)
    ).sum(1)
    np.testing.assert_allclose(direct[w], torque[w], atol=1e-8, rtol=0)
    columns = {
        "frame": np.arange(lo, hi) + offset,
        "time_s": np.arange(hi - lo) * DT + 0.00175,
    }

    def vector(key, v, unit):
        for j, axis in enumerate("xyz"):
            columns[f"{key}_{axis}_{unit}"] = v[w, j]

    vector("com", com, "m")
    for n in (
        "head_top",
        "trunk_c7",
        "trunk_t12",
        "trunk_l_acro",
        "trunk_r_acro",
        "l_foot_heel",
        "r_foot_heel",
        "l_foot_toe",
        "r_foot_toe",
        "l_hand",
        "r_hand",
    ):
        vector(n, at_force(p[n]), "m")
    for s in "lr":
        for landmark in ("elb", "wri"):
            vector(
                s + "_" + landmark,
                at_force(
                    0.5
                    * (p[s + "_" + landmark + "_med"] + p[s + "_" + landmark + "_lat"])
                ),
                "m",
            )
    vector("residual", residual, "N")
    vector("residual_com", torque, "Nm")
    for i, side in enumerate("lr"):
        js = [at_force(v) for v in joints[side]]
        local = [loads[side + "_" + name] for name in ("foot", "shank", "thigh")]
        chain = leg(js, local, F[:, i], M[:, i])
        for name, j, (f, t) in zip(("ankle", "knee", "hip"), js, chain, strict=True):
            vector(side + "_" + name, f, "N")
            vector(side + "_" + name, t, "Nm")
            vector(side + "_" + name + "_center", j, "m")
        vector(side + "_plate", F[:, i], "N")
        vector(side + "_origin", M[:, i], "Nm")
    if not np.isfinite(np.stack(list(columns.values()))).all():
        raise ValueError("nonfinite result")

    def stats(x):
        n = np.linalg.norm(x[w], axis=1)
        return {
            "rms": float(np.sqrt(np.mean(n * n))),
            "peak": float(n.max()),
            "frame": int(offset + lo + n.argmax()),
        }

    meta = {
        "hz": hz,
        "cluster": cluster,
        "force_N": stats(residual),
        "moment_Nm": stats(torque),
        "pw_m": float(pw),
        "pd_m": float(pd),
        "pelvis_rmse_mm": float(1000 * np.sqrt((err[w] ** 2).mean())),
        "length_and_peak_drift_m": lengths,
        "mean_trial_vertical_N": float(forces[:, :, 2].sum(1).mean()),
        "first_300_vertical_N": float(forces[:300, :, 2].sum(1).mean()),
        "last_300_vertical_N": float(forces[-300:, :, 2].sum(1).mean()),
        "mass_kg": MASS,
        "body_weight_N": MASS * G,
        "external_load_verified": False,
        "allow_training": False,
        "bottom_frame": k + offset,
        "center_check": check,
        "thigh_knee": thigh_knee,
    }
    return columns, meta


def export(folder, dest):
    if dest.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("private directory outside Git required")
    data = read(folder)
    dest.mkdir(parents=True, exist_ok=False)
    results = {}
    for label, hz, use_cluster in [
        ("base", 6, True),
        ("low", 4, True),
        ("high", 8, True),
        ("landmarks", 6, False),
        ("functional", 6, True),
        ("chain", 6, True),
    ]:
        columns, meta = solve(
            data, hz, use_cluster, label in ("functional", "chain"), label == "chain"
        )
        with (dest / (label + ".csv")).open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values(), strict=True))
        results[label] = meta
    (dest / "meta.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ground", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(export(args.ground, args.dest)["base"])
