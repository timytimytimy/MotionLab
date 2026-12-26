"""Re-read private CSVs, validate accounting and emit only trial-level summaries."""

import json
import sys
from pathlib import Path

import numpy as np

MODES = ("base", "low", "high", "landmarks", "functional", "chain")


def vector(a, key, unit):
    return np.stack([a[f"{key}_{axis}_{unit}"] for axis in "xyz"], axis=1)


def evaluate(src):
    meta = json.loads((src / "meta.json").read_text())
    if set(meta) != set(MODES):
        raise ValueError("missing or unknown condition")
    reports = {}
    series = {}
    for mode in MODES:
        a = np.genfromtxt(src / (mode + ".csv"), delimiter=",", names=True)
        m = meta[mode]
        if m["allow_training"] is not False or m["external_load_verified"] is not False:
            raise ValueError("eligibility")
        np.testing.assert_array_equal(a["frame"], np.arange(1577, 2041))
        np.testing.assert_allclose(
            a["time_s"], np.arange(464) * 0.004 + 0.00175, atol=1e-12, rtol=0
        )
        if not np.all(np.isfinite(a.view(float))):
            raise ValueError("nonfinite")
        for name, key, unit in [
            ("force_N", "residual", "N"),
            ("moment_Nm", "residual_com", "Nm"),
        ]:
            v = np.linalg.norm(vector(a, key, unit), axis=1)
            stat = m[name]
            np.testing.assert_allclose(
                [stat["rms"], stat["peak"]],
                [np.sqrt(v @ v / len(v)), v.max()],
                atol=1e-8,
                rtol=0,
            )
            if stat["frame"] != a["frame"][v.argmax()]:
                raise ValueError("peak frame")
        res = {
            k: m[k]
            for k in (
                "hz",
                "force_N",
                "moment_Nm",
                "pelvis_rmse_mm",
                "length_and_peak_drift_m",
            )
        }
        res["bottom_y_Nm"] = {}
        res["span_mm"] = {}
        for s in "lr":
            prev = None
            for j in ("ankle", "knee", "hip"):
                name = s + "_" + j
                x = vector(a, name + "_center", "m")
                if prev is not None:
                    res["span_mm"][name] = 1000 * float(
                        np.ptp(np.linalg.norm(x - prev, axis=1))
                    )
                prev = x
                res["bottom_y_Nm"][name] = float(a[name + "_y_Nm"][1816 - 1577])
        if mode in ("landmarks", "functional", "chain"):
            for s in "lr":
                for n in ("plate", "origin", "ankle") + (
                    ("knee",) if mode != "chain" else ()
                ):
                    for field in (
                        ["N"]
                        if n == "plate"
                        else ["Nm"]
                        if n == "origin"
                        else ["N", "Nm"]
                    ):
                        np.testing.assert_allclose(
                            vector(a, s + "_" + n, field),
                            vector(series["base"], s + "_" + n, field),
                            rtol=0,
                            atol=1e-9,
                        )
        series[mode] = a
        reports[mode] = res
    receipt = {
        "trial": "s001_20220513_squat_2",
        "first": 1577,
        "bottom": 1816,
        "last_interval": 2040,
        "n": 464,
        "conditions": reports,
        "calibration": meta["functional"]["center_check"],
    }
    for k in (
        "mean_trial_vertical_N",
        "first_300_vertical_N",
        "last_300_vertical_N",
        "mass_kg",
        "body_weight_N",
        "external_load_verified",
        "allow_training",
    ):
        receipt[k] = meta["base"][k]
    return receipt, series


def render(series):
    def group(a):
        return {
            k: a[k].round(6).tolist()
            for k in a.dtype.names
            if k.endswith(("_m", "_y_Nm"))
            or k.startswith("residual")
            or "_plate_z_" in k
        }

    payload = {
        k: group(v) for k, v in series.items() if k in ("base", "functional", "chain")
    }
    return (
        Path(__file__)
        .with_suffix(".html")
        .read_text(encoding="utf8")
        .replace(
            "/*DATA*/null", json.dumps(payload, allow_nan=False, separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    src = Path(sys.argv[1])
    if src.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("private directory required")
    receipt, series = evaluate(src)
    (src / "audit.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    (src / "report.html").write_text(render(series), encoding="utf8")
