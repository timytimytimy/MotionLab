"""Read MuscleMimic 1.0.6 source MJCF, without meshes, MuJoCo, a GPU or weights.

This is a source-level diagnostic, not a compiled-model or squat feasibility test.
Pass the musclemimic_models/model directory from the pinned release.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def inspect(root):
    hashes = {}

    def read(path):
        data = (root / path).read_bytes()
        hashes[path] = hashlib.sha256(data).hexdigest()
        return ET.fromstring(data)

    legs = read("leg/assets/myolegs_chain.xml")
    torso = read("torso/assets/myotorso_bimanual_chain.xml")
    arms = read("arm/assets/myoarm_bimanual_body.xml")
    assets = [read("leg/assets/myolegs_assets.xml"), read("torso/assets/myotorso_assets.xml")]
    joints = {j.attrib["name"]: j for body in (legs, torso) for j in body.iter("joint")}
    pairs = [j for asset in assets for j in asset.findall(".//equality/joint")]

    def limits(name):
        j = joints[name]
        if float(j.get("ref", "0")) != 0:
            raise ValueError(f"nonzero reference: {name}")
        return tuple(map(float, j.attrib["range"].split()))

    axes = [f"{name}_{side}" for side in ("r", "l")
            for name in ("hip_flexion", "knee_angle", "ankle_angle")]
    ranges = {name: list(map(math.degrees, limits(name))) for name in axes + ["flex_extension"]}
    slopes = {}
    knee, trunk = {}, list(limits("flex_extension"))
    for j in pairs:
        source, target = j.get("joint2"), j.attrib["joint1"]
        if source not in {"knee_angle_r", "knee_angle_l", "flex_extension"}:
            continue
        if j.get("active", "true") != "true":
            raise ValueError(f"inactive equality: {target}")
        coeff = list(map(float, j.attrib["polycoef"].split()))
        lo, hi = limits(target)
        if source == "flex_extension":
            if coeff[0] or coeff[1] <= 0 or any(coeff[2:]):
                raise ValueError(f"expected positive linear coupling: {target}")
            slopes[target] = coeff[1]
            trunk = [max(trunk[0], lo / coeff[1]), min(trunk[1], hi / coeff[1])]
            continue
        a, b = limits(source)
        points = [a + (b - a) * i / 10000 for i in range(10001)]
        values = [sum(c * x**n for n, c in enumerate(coeff)) for x in points]
        knee[target] = {"unit": "m" if joints[target].get("type") == "slide" else "rad",
                        "max_excess": max(0, lo - min(values), max(values) - hi)}
    if len(knee) != 14 or len(slopes) != 5 or trunk[0] > trunk[1]:
        raise ValueError("unexpected coupling layout")
    return {"scope": "source_xml_only", "sha256": hashes, "nominal_deg": ranges,
            "trunk_linear_intersection_deg": list(map(math.degrees, trunk)),
            "knee_coupling": knee, "trunk_slopes": slopes,
            "arm_collision_candidates": [g.get("name") for g in arms.iter("geom")
                                         if g.get("class") == "myo_coll"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(inspect(parser.parse_args().root), indent=2, allow_nan=False))
