"""Build pinned MyoFullBody CPU fixtures. Never mutate installed assets."""

import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import musclemimic_models as models
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "handbook/body-protocol.json").read_text())
SOURCE = Path(models.get_xml_path("myofullbody"))
SNU = {
    "snu-body.xml": "3602c99b62ec4011465f7f8b496d1ffbf0f012b722da27c1edfc0d2c5876a6cf",
    "snu-muscles.xml": "c9d138019b821920113dc0597a811620d9a598bd80862e21811902458d664907",
}
PARTS = (
    "Pectineus",
    "Obturator_Internus",
    "Obturator_Externus",
    "Superior_Gemellus",
    "Inferior_Gemellus",
    "Quadratus_Femoris",
    "Popliteus",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(full):
    with (ROOT / "handbook/body-inventory.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {
        k: {r["name"] for r in rows if r["kind"] == k and (full or r["W0"] == "kept")}
        for k in ("joint", "actuator")
    }


def fixture(full=True, *, source=SOURCE):
    spec = mj.MjSpec.from_file(str(source))
    spec.nkey = 0
    for key in list(spec.keys):
        spec.delete(key)
    for sensor in list(spec.sensors):
        if sensor.type != mj.mjtSensor.mjSENS_TOUCH:
            spec.delete(sensor)
    spec.body("Full Body").pos = [0, 0, 1]
    spec.body("Full Body").quat = [2**-0.5, 0, 0, 2**-0.5]
    spec.option.timestep = 0.002
    for kind, elements in (("joint", spec.joints), ("actuator", spec.actuators)):
        if {x.name for x in elements} != inventory(True)[kind]:
            raise ValueError(f"unexpected {kind} inventory")
    if not full:
        keep = inventory(False)
        removed = set()
        for a in list(spec.actuators):
            if a.name not in keep["actuator"]:
                removed.add(a.target)
                spec.delete(a)
        for t in list(spec.tendons):
            if t.name in removed:
                spec.delete(t)
        for j in list(spec.joints):
            if j.name not in keep["joint"]:
                spec.delete(j)
    return spec


def add_probes(spec, folder):
    """Register geometrical SNU paths only. No donor strength, drive or passive force."""
    for p, sha in SNU.items():
        if digest(folder / p) != sha:
            raise ValueError(f"unexpected donor: {p}")
    body, muscles = [ET.parse(folder / p) for p in SNU]
    sites = {
        p.get("name"): (b.get("name"), np.fromstring(p.get("pos"), sep=" "))
        for b in body.iter("body")
        for p in b.findall("site")
        if p.get("name")
    }

    # SNU +x forward, +y left, +z up -> local MyoLeg axes x forward, y up, z right.
    def axes(v):
        return np.array([v[0], v[2], -v[1]])

    def origin(name):
        node = body.find(f".//body[@name='{name}']")
        if node.get("quat") != "1 0 0 0":
            raise ValueError(name)
        return axes(np.fromstring(node.get("pos"), sep=" "))

    for side in ("L", "R"):
        suffix = "_" + side.lower()
        hip, knee, ankle = [origin(k + side) for k in ("Femur", "Tibia", "Talus")]
        fem, tib, tal = [spec.body(k + suffix) for k in ("femur", "tibia", "talus")]
        # Anchor pelvis at each hip, femur at hip, tibia at knee. Scale by span or length.
        mapping = {
            "Pelvis": ("pelvis", hip, fem.pos, abs(fem.pos[2] / hip[2])),
            "Femur" + side: (
                fem.name,
                0,
                0,
                np.linalg.norm(tib.pos) / np.linalg.norm(knee),
            ),
            "Tibia" + side: (
                tib.name,
                0,
                0,
                np.linalg.norm(tal.pos) / np.linalg.norm(ankle),
            ),
        }
        for part in PARTS:
            label = side + "_" + part
            path = muscles.find(f".//spatial[@name='{label}']")
            if path is None or len(path) < 2 or any(p.tag != "site" for p in path):
                raise ValueError(label)
            tendon = spec.add_tendon(name="probe_" + label, stiffness=0, damping=0)
            for p in path:
                name = p.attrib["site"]
                owner, xyz = sites[name]
                dest, start, end, scale = mapping[owner]
                spec.body(dest).add_site(
                    name="probe_" + name,
                    pos=end + scale * (axes(xyz) - start),
                    size=[0.001, 0, 0],
                )
                tendon.wrap_site("probe_" + name)


def compile_body(full=True, donor=None):
    spec = fixture(full)
    if donor is not None:
        add_probes(spec, donor)
        thumb_probes(spec, donor)
    m = spec.compile()
    keep = inventory(full)
    if (
        {m.joint(i).name for i in range(m.njnt)} != keep["joint"]
        or {m.actuator(i).name for i in range(m.nu)} != keep["actuator"]
        or (m.njnt, m.nu, m.na, m.neq, m.npair, m.nsensor)
        != ((123, 416, 416, 51, 75, 4) if full else (83, 354, 354, 51, 75, 4))
    ):
        raise ValueError("unexpected compiled layout")
    if not (
        np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
        and np.all(m.actuator_dyntype == mj.mjtDyn.mjDYN_MUSCLE)
        and sorted(m.actuator_actadr) == list(range(m.nu))
    ):
        raise ValueError("activation or transmission mismatch")
    return m


def independent(m):
    if not (
        np.all(m.eq_type == mj.mjtEq.mjEQ_JOINT)
        and np.all(m.eq_active0)
        and not set(m.eq_obj1id).intersection(m.eq_obj2id)
    ):
        raise ValueError("expected one-level joint polynomials")
    return np.setdiff1d(np.arange(1, m.njnt), m.eq_obj1id)


def project(m, d):
    """Complete dependent coordinates and return dqvel / d(independent speed)."""
    ids = independent(m)
    basis = np.eye(m.nv)[:, m.jnt_dofadr[ids]]
    a, b = m.eq_obj1id, m.eq_obj2id
    u = np.where(b < 0, 0, (d.qpos - m.qpos0)[m.jnt_qposadr[b]])
    c = m.eq_data[:, :5]
    d.qpos[m.jnt_qposadr[a]] = m.qpos0[m.jnt_qposadr[a]] + (
        c * u[:, None] ** np.arange(5)
    ).sum(1)
    slope = (c[:, 1:] * np.arange(1, 5) * u[:, None] ** np.arange(4)).sum(1)
    basis[m.jnt_dofadr[a]] = np.where(
        b[:, None] < 0, 0, slope[:, None] * basis[m.jnt_dofadr[b]]
    )
    mj.mj_forward(m, d)
    return basis


HAND = {
    "ms-hand.xml": "582e4918e2e082d0954a5367ede4455696a601a368829533e977bf174232b026",
    "ms-tendon.xml": "7835fb9ab99b0414e30014280a778b61f78519d4621a433eb25170dff12dc272",
}


def thumb_probes(spec, folder):
    """Copy only sites with congruent local landmarks. Reflect polar vectors for left."""
    for p, sha in HAND.items():
        if digest(folder / p) != sha:
            raise ValueError(p)
    body, tendons = [ET.parse(folder / p) for p in HAND]
    sites = {
        p.get("name"): (b, p) for b in body.iter("body") for p in b.findall("site")
    }
    for side, sign in (("r", 1), ("l", -1)):
        mirror = np.array([1, 1, sign])
        for part in ("APB", "FPB", "ADPt", "ADPo"):
            key = "thumb_" + side + "_" + part
            tendon = spec.add_tendon(name=key, stiffness=0, damping=0)
            path = tendons.find(f".//spatial[@name='{part}_tendon']")
            for i, node in enumerate(path):
                owner, p = sites[node.attrib["site"]]
                dest = spec.body(owner.attrib["name"] + "_" + side)
                if not np.allclose(
                    dest.pos, mirror * np.fromstring(owner.attrib["pos"], sep=" ")
                ):
                    raise ValueError("thumb reference frame mismatch")
                name = key + str(i)
                dest.add_site(
                    name=name,
                    pos=mirror * np.fromstring(p.attrib["pos"], sep=" "),
                    size=[0.001, 0, 0],
                )
                tendon.wrap_site(name)
