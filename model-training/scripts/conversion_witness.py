"""Paired upstream snapshots; these are NOT the conversion history of MyoFullBody."""

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from passive_audit import decode


def witness(folder):
    root = ET.parse(folder / "gait2354.osim")
    rows = {
        n.get("name"): dict(
            slack=float(n.findtext("tendon_slack_length")),
            fiber=float(n.findtext("optimal_fiber_length")),
        )
        for n in root.iter("Thelen2003Muscle")
        if n.find("tendon_slack_length") is not None
    }
    for index in range(1, 4):
        step = f"cvt{index}"
        for a in ET.parse(folder / f"gait2354_{step}.xml").iter():
            if "lengthrange" not in a.attrib:
                continue
            lengths = np.fromstring(a.get("lengthrange"), sep=" ")
            params = np.fromstring(
                a.get("biasprm", a.get("range", "0.75 1.05")), sep=" "
            )[:2]
            row = rows[a.get("name")]
            row[step] = dict(
                pair=np.r_[lengths, params].tolist(), offset=decode(lengths, params)[1]
            )
    if len(rows) != 54 or not all(
        "cvt1" in x and "cvt2" in x and "cvt3" in x for x in rows.values()
    ):
        raise ValueError("incomplete fixture")
    return rows


if __name__ == "__main__":
    print(json.dumps(witness(Path(sys.argv[1])), indent=2))
