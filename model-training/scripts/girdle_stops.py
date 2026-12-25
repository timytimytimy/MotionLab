"""Diagnose inherited coordinate limits. No change to a default training asset."""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from body_variant import AC, SC
from exact_joints import Exact
from joint_source import checked
from native_report import save
from scapula_release import run


def ranges(folder):
    root = ET.parse(checked(folder, "arm"))
    m = Exact(folder).m
    master = float(
        root.find(".//Coordinate[@name='shoulder_elv']").findtext("range").split()[1]
    )
    for key in SC + AC:
        coord = root.find(f".//Coordinate[@name='{key}']")
        link = root.find(f".//CoordinateCouplerConstraint[@name='{key}_con']")
        if (
            link.findtext("independent_coordinate_names") != "shoulder_elv"
            or link.findtext("isDisabled") != "false"
        ):
            raise ValueError("link")
        x, y = [
            np.fromstring(link.findtext(".//" + tag), sep=" ") for tag in ("x", "y")
        ]
        if len(x) != 2 or x[0] or y[0]:
            raise ValueError("not linear")
        for side in "rl":
            j = m.joint(key + "_" + side)
            (row,) = np.flatnonzero(m.eq_obj1id == j.id)
            coef = m.eq_data[row, :5]
            if np.count_nonzero(coef) != 1 or not coef[1]:
                raise ValueError("mapping")
            edge = max(abs(j.range))
            yield {
                "name": j.name,
                "donor_clamped": coord.findtext("clamped"),
                "donor_span": coord.findtext("range"),
                "spline_end_deg": np.degrees(x[-1]),
                "donor_slope": y[-1] / x[-1],
                "host_slope": coef[1],
                "host_limit": edge,
                "limited": int(j.limited[0]),
                "equivalent_elevation_deg": np.degrees(edge / abs(coef[1])),
                "master_end_deg": np.degrees(master),
                "overshoot_at_master_end_deg": np.degrees(abs(coef[1]) * master - edge),
            }


if __name__ == "__main__":
    folder, lib, src, out, ms = sys.argv[1:]
    if ms == "1":
        save(Path(out), "ranges", list(ranges(Path(folder))))
    save(
        Path(out),
        "diagnostic_" + ms,
        list(run(Path(folder), lib, Path(src), 120, float(ms), diagnostic=True)),
    )
