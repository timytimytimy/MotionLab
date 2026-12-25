"""Inventory MuscleMimic 1.0.6 MJCF with the pinned SuperMimic finger exclusions.

Source audit only. No mesh loading, MJCF defaults, runtime indices or dynamics.
Usage: python audit_lifts.py MODEL_DIR MYOFULLBODY_CONSTANTS_PY OUTPUT_CSV
"""
import argparse
import ast
import csv
import itertools
import math
from pathlib import Path
import xml.etree.ElementTree as ET


def expand(path, root):
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError("include outside model directory")
    tree = ET.parse(path).getroot()
    for parent in list(tree.iter()):
        for child in list(parent):
            if child.tag == "include":
                parent[list(parent).index(child):list(parent).index(child)+1] = list(
                    expand(path.parent / child.attrib["file"], root))
    return tree


def exclusions(path):
    # Read only literal name lists from the pinned source. Never import the trainer.
    nodes = {s.target.id: s.value for s in ast.parse(path.read_text()).body
             if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)}
    gen = nodes["FINGER_JOINTS"].args[0]
    loops = {g.target.id: ast.literal_eval(g.iter) for g in gen.generators}
    fingers = {f"{n}_{side}" for n in loops["name"] for side in loops["side"]}
    right = set(ast.literal_eval(nodes["_RIGHT_FINGER_MUSCLES"]))
    return fingers, right | {n + "_left" for n in right}


def audit(root, constants):
    xml = expand(root / "body/myofullbody.xml", root.resolve())
    if xml.find("compiler").get("angle") != "radian":
        raise ValueError("unexpected angle unit")
    finger_j, finger_m = exclusions(constants)
    owners, joints, actuators = {}, {}, {}
    for body in xml.iter("body"):
        for x in body:
            if "name" not in x.attrib:
                continue
            name = x.attrib["name"]
            if x.tag in ("site", "geom"):
                owners[x.tag, name] = body.attrib["name"]
            if x.tag in ("freejoint", "joint"):
                joints[name] = body.attrib["name"], x
    eq = {j.attrib["joint1"]: j.get("joint2", "locked") for j in xml.findall("equality/joint")}
    tendons = {x.attrib["name"]: x for x in xml.findall("tendon/spatial")}
    for x in xml.findall("actuator/*"):
        tendon = x.attrib["tendon"]
        parts = [owners[k, item.get(k)] for item in tendons[tendon]
                 for k in ("site", "geom") if item.get(k)]
        if len(parts) < 2:
            raise ValueError(f"unresolved path {tendon}")
        actuators[x.attrib["name"]] = tendon, " > ".join(n for n, _ in itertools.groupby(parts))
    if (len(joints), len(eq), len(actuators), len(finger_j), len(finger_m)) != (123, 51, 416, 40, 62):
        raise ValueError("inventory differs from pinned model")
    if not (finger_j <= joints.keys() and finger_m <= actuators.keys()
            and eq.keys() <= joints.keys() and not finger_j.intersection(eq)):
        raise ValueError("invalid joint or finger mapping")
    for name, (body, j) in sorted(joints.items()):
        unit = "m" if j.get("type") == "slide" else "deg"
        bounds = [float(v) for v in j.get("range", "").split()]
        if unit == "deg":
            bounds = [round(math.degrees(v), 4) for v in bounds]
        limits = " .. ".join(map(str, bounds)) + " " + unit if bounds else ""
        yield ("joint", name, "removed" if name in finger_j else "kept", body,
               eq.get(name, "free_root" if j.tag == "freejoint" else "independent"), limits)
    for name, (tendon, route) in sorted(actuators.items()):
        yield ("actuator", name, "removed" if name in finger_m else "kept", route, tendon, "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("model_dir", "constants", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    rows = list(audit(args.model_dir, args.constants))
    with args.output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("kind", "name", "W0", "body_or_path", "dependency_or_tendon", "declared_range"))
        writer.writerows(rows)
