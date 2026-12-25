"""Audit candidate paths in pinned upstream files. No compilation or force validation."""
import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def one(root, path):
    items = root.findall(path)
    if len(items) != 1:
        raise ValueError(f"{path}: expected one match, got {len(items)}")
    return items[0]


def mjcf(folder, prefix, bodies, tendons, actuators, names):
    body, tendon, actuator = (ET.parse(folder / p).getroot() for p in (bodies, tendons, actuators))
    owners = {}
    for bone in body.iter("body"):
        for site in bone.findall("site"):
            key = site.get("name")
            if key:
                if key in owners:
                    raise ValueError(f"ambiguous site {key}")
                owners[key] = bone.attrib["name"]
    for name in names:
        act = one(actuator, f".//actuator/*[@name='{name}']")
        key = act.attrib["tendon"]
        route = one(tendon, f".//spatial[@name='{key}']")
        yield prefix, name, [owners[p.attrib["site"]] for p in route.findall("site")]


def audit(folder):
    parts = ("Pectineus Obturator_Internus Obturator_Externus Superior_Gemellus "
             "Inferior_Gemellus Quadratus_Femoris Popliteus Transversus_Abdominis "
             "Transversus_Abdominis2 Transversus_Abdominis4").split()
    yield from mjcf(folder, "SNU", "snu-body.xml", "snu-muscles.xml", "snu-muscles.xml",
                    [side + n for side in ("L_", "R_") for n in parts])
    yield from mjcf(folder, "MS_right", "ms-hand.xml", "ms-tendon.xml", "ms-muscle.xml",
                    "ADPt ADPo APB FPB OPP ADM FDM ODM".split())
    shoulder = ET.parse(folder / "shoulder.osim").getroot()
    for name in ("Rhomboideus_S", "Rhomboideus_I", "PectoralisMinor"):
        muscle = one(shoulder, f".//Millard2012EquilibriumMuscle[@name='{name}']")
        yield "TSM", name, [p.text.strip() for p in muscle.findall(".//socket_parent_frame")]


if __name__ == "__main__":
    rows = list(audit(Path(sys.argv[1])))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("source", "actuator", "site_or_frame_owners_in_order"))
    for source, name, path in rows:
        if len(set(path)) < 2:
            raise ValueError(f"{name}: check attachments")
        out.writerow((source, name, " > ".join(path)))
