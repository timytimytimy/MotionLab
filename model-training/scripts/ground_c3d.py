"""Read only the GroundLink fields we use, isolated from OpenSim's libezc3d.

On macOS the two wheels can bind to an incompatible version of the same
library, even crashing the interpreter. Keep the decoder in a clean process
and transfer plain arrays. No pickle and no persistent motion cache.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _extract(path, dest, force):
    import ezc3d

    c = ezc3d.c3d(path, extract_forceplat_data=force)
    point = c["parameters"]["POINT"]
    arrays = {
        "points": c["data"]["points"],
        "residuals": c["data"]["meta_points"]["residuals"],
        "first_frame": c["header"]["points"]["first_frame"],
        **{key: point[key]["value"] for key in ("LABELS", "RATE", "UNITS")},
    }
    if force:
        arrays["analog"] = c["parameters"]["ANALOG"]["RATE"]["value"]
        for i, plate in enumerate(c["data"]["platform"]):
            for key in (
                "corners",
                "force",
                "moment",
                "center_of_pressure",
                "Tz",
                "unit_force",
                "unit_moment",
                "unit_position",
            ):
                arrays[f"{i}_{key}"] = plate[key]
        arrays["count"] = len(c["data"]["platform"])
    np.savez(dest, **arrays)


def c3d(path, *, extract_forceplat_data=False):
    if sys.platform != "darwin":
        import ezc3d

        return ezc3d.c3d(str(path), extract_forceplat_data=extract_forceplat_data)

    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "fields.npz"
        env = os.environ.copy()
        env.pop("DYLD_LIBRARY_PATH", None)  # Set globally by OpenSim on macOS
        subprocess.run(
            [
                sys.executable,
                "-I",
                __file__,
                str(path),
                str(file),
                str(int(extract_forceplat_data)),
            ],
            env=env,
            check=True,
        )
        with np.load(file, allow_pickle=False) as z:
            data = {"points": z["points"], "meta_points": {"residuals": z["residuals"]}}
            params = {
                "POINT": {key: {"value": z[key]} for key in ("LABELS", "RATE", "UNITS")}
            }
            if extract_forceplat_data:
                params["ANALOG"] = {"RATE": {"value": z["analog"]}}
                data["platform"] = [
                    {
                        k.split("_", 1)[1]: z[k].item() if z[k].ndim == 0 else z[k]
                        for k in z.files
                        if k.startswith(f"{i}_")
                    }
                    for i in range(z["count"].item())
                ]
            return {
                "data": data,
                "parameters": params,
                "header": {"points": {"first_frame": z["first_frame"].item()}},
            }


if __name__ == "__main__":
    _extract(sys.argv[1], sys.argv[2], bool(int(sys.argv[3])))
