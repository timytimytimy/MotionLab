"""Isolate total mass from COM path and filtering, without changing a model."""

import json
import sys
from pathlib import Path

import numpy as np
from squat_id import GRAVITY, MASS
from squat_id_review import evaluate, vector


def rms(x):
    return np.sqrt((x * x).mean(0)).tolist()


def audit(analysis, path):
    with np.load(analysis, allow_pickle=False) as a:
        frame = a["frame"]
        force = a["wrench"][:, :, :3].sum(1)
        com = a["com"]
        dt = float(a["dt"])
        mass = float(a["mass"])
        root = a["root"][:, :3]
    np.testing.assert_array_equal(frame, 1514.5 + np.arange(236) * 2.5)
    if dt != 0.01 or not np.isfinite(mass) or mass <= 0:
        raise ValueError("clock or mass")
    # Root is sum(m_i*(a_i-g)) minus the exact same measured force.
    # Uniform mass scaling holds all trajectories and relative mass fractions fixed.
    eff = (root + force) / mass
    alt = MASS * eff - force
    finite = np.gradient(np.gradient(com, dt, axis=0), dt, axis=0) - GRAVITY
    window = (frame >= 1577) & (frame < 2041)
    check = slice(2, -2)
    series = evaluate(path)[1]
    info = {
        "mass_kg": mass,
        "reference_kg": MASS,
        "gravity_difference_N": float((MASS - mass) * GRAVITY[2]),
        "root_vs_com_rms_N": rms((finite - eff)[check] * mass),
        "original_rms_N": rms(root),
        "mass_only_rms_N": rms(alt),
        "common_n": int(window.sum()),
        "common_original_rms_N": rms(root[window]),
        "common_mass_only_rms_N": rms(alt[window]),
        "common_measured_mean_N": force[window].mean(0).tolist(),
        "common_original_mean_N": root[window].mean(0).tolist(),
        "common_mass_only_mean_N": alt[window].mean(0).tolist(),
        "variants": {},
        "allow_training": False,
    }
    for name, a in series.items():
        # Align each estimate by the mean time of the eight analog samples.
        f = a["frame"]

        def sample(x, f=f):
            return np.stack([np.interp(frame[window], f, col) for col in x.T], axis=1)

        plate = sample(vector(a, "l_plate", "N") + vector(a, "r_plate", "N"))
        ref = sample(vector(a, "residual", "N"))
        on_same_force = ref + plate - force[window]
        info["variants"][name] = {
            "original_filter_rms_N": rms(ref),
            "force_difference_rms_N": rms(plate - force[window]),
            "same_force_rms_N": rms(on_same_force),
            "kinematics_difference_rms_N": rms(on_same_force - alt[window]),
        }
    return info


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, allow_nan=False
        )
    )
