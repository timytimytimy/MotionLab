"""Audit only. Never mutate released assets or rewrite trajectories."""

import hashlib
import sys
import xml.etree.ElementTree as ET
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from body_cpu import fixture
from native_report import save

OLD = (
    "ae472d79a22c94458cf326cde81b466b74922c0e4a768524661af090ac473692",
    "32b11b363d104f35e6db5331ef89be9df14e3a2189428f471cbc217377ecf436",
)
FLIPS = {"knee_angle_rotation3_l", "knee_angle_translation2_l"}


def read_release(path, sha, m):
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError("unexpected wheel")
    with ZipFile(path) as z:

        def read(name):
            return ET.fromstring(
                z.read("musclemimic_models/model/leg/assets/myolegs_" + name + ".xml")
            )

        coeff = {
            a.get("joint1"): np.fromstring(a.get("polycoef"), sep=" ")
            for a in read("assets").iter("joint")
            if a.get("joint1", "").startswith("knee_angle")
        }
        axes = {
            a.get("name"): np.fromstring(a.get("axis"), sep=" ")
            for a in read("chain").iter("joint")
            if a.get("name") in coeff
        }
    current = {
        m.joint(j).name: m.eq_data[i, :5]
        for i, j in enumerate(m.eq_obj1id)
        if m.joint(j).name.startswith("knee_angle")
    }
    if (
        len(current) != 14
        or current.keys() != coeff.keys()
        or axes.keys() != coeff.keys()
    ):
        raise ValueError("knee inventory")
    for n, v in current.items():
        if not np.allclose(
            m.joint(n).axis, axes[n] / np.linalg.norm(axes[n]), atol=1e-10, rtol=0
        ):
            raise ValueError("axis " + n)
        if not np.array_equal(v * (-1 if n in FLIPS else 1), coeff[n]):
            raise ValueError("coupler " + n)
    return current, coeff


def rmse(a):
    return float(np.mean(a * a) ** 0.5)


def measure(m, old, new, path, index):
    with np.load(path, allow_pickle=False) as x:
        q = x["qpos"].astype(float)
        if (
            x["joint_names"].tolist() != [m.joint(i).name for i in range(m.njnt)]
            or q.shape != (len(q), m.nq)
            or len(q) < 2
            or not np.isfinite(q).all()
        ):
            raise ValueError("invalid pose")

    def at(name):
        return q[:, m.joint(name).qposadr[0]]

    for n in sorted(new):
        master = "knee_angle_" + n[-1]
        a = at(master)
        v = at(n)
        lower, upper = m.joint(n).range
        predicted = np.polynomial.polynomial.polyval(a, new[n])
        legacy = np.polynomial.polynomial.polyval(a, old[n])
        if (
            m.qpos0[m.joint(master).qposadr[0]] != 0
            or m.qpos0[m.joint(n).qposadr[0]] != 0
        ):
            raise ValueError("unexpected rest offset")
        yield dict(
            sample=index,
            frames=len(q),
            name=n,
            unit="m" if "translation" in n else "rad",
            old_rmse=rmse(v - legacy),
            new_rmse=rmse(v - predicted),
            old_incompatible=int(np.sum((legacy < lower) | (legacy > upper))),
            new_incompatible=int(np.sum((predicted < lower) | (predicted > upper))),
            observed_peak=float(abs(v - predicted).max()),
        )


if __name__ == "__main__":
    if version("musclemimic-models") != "1.0.6":
        raise ValueError("host version")
    m = fixture(False).compile()
    for path, sha in zip(sys.argv[1:3], OLD, strict=True):
        new, old = read_release(Path(path), sha, m)
    save(
        Path(sys.argv[3]),
        "knees",
        [row for i, f in enumerate(sys.argv[4:]) for row in measure(m, old, new, f, i)],
    )
