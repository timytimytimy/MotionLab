"""Reparent and restore the abdominal pivot in a temporary copy. No new constraints."""

import json
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from body_cpu import SOURCE, fixture
from body_variant import lat_reference, mobilize
from knee_frames import restore
from mechanics import project, setup
from paired_mechanics import paired


def restore_glutes(path):
    # The pinned host already provides the pelvis cylinders and via points.
    tree = ET.parse(path)
    for side in "rl":
        # P3 of glmax1 enters its cylinder. Never activate its discontinuous path.
        key = f"glmax2_{side}"
        tendon = tree.find(f".//spatial[@name='{key}_tendon']")
        if tendon is None or [p.get("site") for p in tendon] != [
            f"{key}-P{i}" for i in range(1, 5)
        ]:
            raise ValueError("unexpected hip routing")
        tendon.insert(2, ET.Element("geom", geom=f"Gmax2_at_pelvis_{side}_wrap"))
    tree.write(path)


def variant(
    folder,
    mode="pivot",
    straight=False,
    shaft=False,
    *,
    spec_hook=None,
    direct_il=False,
    guides=None,
    biceps_skip=(),
):
    if guides is not None and not straight:
        raise ValueError("straight required")
    if mode not in ("base", "parent", "pivot"):
        raise ValueError(mode)
    with tempfile.TemporaryDirectory() as temp:
        dest = Path(temp) / "model"
        shutil.copytree(SOURCE.parents[1], dest)
        if os.getenv("MOTIONLAB_GLUTE_WRAP"):
            if not os.getenv("MOTIONLAB_KNEE_2023"):
                raise ValueError("requires high knee")
            restore_glutes(dest / "leg/assets/myolegs_tendon.xml")
        chain = dest / "torso/assets/myotorso_bimanual_chain.xml"
        tree = ET.parse(chain)
        sac = tree.find(".//body[@name='sacrum']")
        l5 = sac.find("body[@name='lumbar5']")
        abdomen = l5.find("body[@name='Abdomen']")
        if mode != "base":
            anchor = np.fromstring(l5.get("pos"), sep=" ")
            offset = np.fromstring(abdomen.get("pos"), sep=" ")
            abdomen.set("pos", " ".join(map(str, anchor + offset)))
            if mode == "pivot":
                abdomen.find("joint[@name='Abs_r3']").set(
                    "pos", " ".join(map(str, -offset))
                )
            l5.remove(abdomen)
            sac.append(abdomen)
            tree.write(chain)
        if straight or direct_il:
            assets = dest / "torso/assets/myotorso_assets.xml"
            a = ET.parse(assets)
            for s in "rl":
                targets = [("rect_abd", "Cylinder_abdomen")] if straight else []
                if direct_il:
                    targets += [(f"IL_L{k}", "back_cylinder_l") for k in (2, 3, 4)]
                for name, geom in targets:
                    t = a.find(f".//spatial[@name='{name}_{s}_tendon']")
                    if [v.tag for v in t] != ["site", "geom", "site"] or t[1].get(
                        "geom"
                    ) != geom:
                        raise ValueError("review path before removing wrap")
                    t.remove(t[1])
            if guides is not None:
                if not straight or set(guides) != set("rl"):
                    raise ValueError("abdominal guides")
                for side, items in guides.items():
                    t = a.find(f".//spatial[@name='rect_abd_{side}_tendon']")
                    for j, (body, xyz) in enumerate(items):
                        key = f"guide_{side}_{j}"
                        ET.SubElement(
                            tree.find(f".//body[@name='{body}']"),
                            "site",
                            name=key,
                            pos=" ".join(map(str, xyz)),
                            rgba="0 0 0 0",
                        )
                        t.insert(j + 1, ET.Element("site", site=key))
                tree.write(chain)
            a.write(assets)
        if biceps_skip:
            assets = dest / "arm/assets/myoarm_bimanual_assets.xml"
            a = ET.parse(assets)
            for s in ("", "_left"):
                t = a.find(f".//spatial[@name='BIClong_tendon{s}']")
                for key in biceps_skip:
                    g = {
                        "shoulder": "BIClong_ellipsoid_BIClong",
                        "elbow": "Elbow_BIC_BRD_ellipsoid_BIClong",
                    }[key] + s
                    (x,) = t.findall(f"geom[@geom='{g}']")
                    t.remove(x)
            a.write(assets)
        spec = fixture(source=dest / "body" / SOURCE.name)
        mobilize(spec)
        restore(spec, folder / "raj.osim")
        if shaft:
            from pull_reach import add_shaft

            add_shaft(spec)
        if spec_hook is not None:
            spec_hook(spec)
        m = spec.compile()
        lat_reference(m)
        return m


def wrap_scan(m, mode):
    for p in (0, 1, 2):
        d, _ = setup(m, p)
        ids = [m.actuator("rect_abd_" + s).id for s in "rl"]
        t = m.actuator_trnid[ids, 0]
        for q in np.linspace(*m.joint("flex_extension").range, 421):
            d.joint("flex_extension").qpos[0] = q
            project(m, d)
            yield [
                mode,
                p,
                q,
                *d.actuator_length[ids].tolist(),
                *d.ten_wrapnum[t].tolist(),
            ]


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    for mode in ("base", "parent", "pivot", "straight"):
        m = variant(folder, "pivot" if mode == "straight" else mode, mode == "straight")
        if mode in ("base", "straight"):
            for r in wrap_scan(m, mode):
                print(json.dumps(r))
        for r in paired(m, folder, "torso"):
            if r["name"].startswith(("EO", "IO", "rect_abd", "Ps_", "MF_")):
                print(json.dumps(dict(mode=mode, **r)), flush=True)
