"""Export the assembled right shoulder as relative poses, never as forces.

Run with the same upstream directory and OpenSim environment as run.py.
Output order: retraction, elevation, upward rotation (fastest index).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import opensim as osim
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from run import MODEL, BLOBS

axes = [list(range(-25, 21, 5)), list(range(-10, 26, 5)), list(range(-8, 33, 4))]
shift = -5  # Same assembly offset as the default bench force atlas.


def export(root, check=False):
    import hashlib
    data = (root / MODEL).read_bytes()
    digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    if digest != BLOBS[MODEL]:
        raise ValueError("Unexpected TSM revision")
    osim.Logger.setLevelString("error")
    model = osim.Model(str(root / MODEL))
    state = model.initSystem()
    cs = model.getCoordinateSet()
    coords = [cs.get(i) for i in range(cs.getSize())]
    defaults = np.array([c.getDefaultValue() for c in coords])
    defaults[:6] = 0
    scap = model.getBodySet().get("scapula")
    gh = model.getJointSet().get("GlenoHumeral").getChildFrame()
    ac = model.getConstraintSet().get("AC")
    if not ac.isEnforced(state):
        raise ValueError("Missing AC closure")
    if [c.getName() for c in coords[8:11]] != [
        "scapula_abduction", "scapula_elevation", "scapula_upward_rot"
    ]:
        raise ValueError("Unexpected shoulder coordinates")

    def pose(retract, lift, upward):
        # Match ik.fit: only retraction is imposed after assembly. The other
        # two controls seed assembly and are not measured joint angles.
        def residual(delta):
            q = defaults.copy()
            q[8:11] += np.radians([-delta, lift + shift, upward - 4])
            for coord, value in zip(coords, q):
                coord.setValue(state, float(value), False)
            model.assemble(state)
            return np.degrees(defaults[8] - coords[8].getValue(state)) - retract

        err = residual(brentq(residual, -55, 55))
        model.realizePosition(state)
        if abs(err) > 1e-5 or np.linalg.norm(state.getQErr().to_numpy()) > 1e-6:
            raise ValueError((retract, lift, upward, err))
        q = scap.getRotationInGround(state).convertRotationToQuaternion()
        return (gh.getPositionInGround(state).to_numpy().copy(),
                Rotation.from_quat([q.get(i) for i in (1, 2, 3, 0)]))

    _, neutral = pose(0, 0, 4)
    if check:
        # Exercise the shipped JS interpolation and compare against fresh
        # assemblies, independently of the sphere projection and rig fit.
        import subprocess
        cases = [(r, l, u) for r in (-22.5, -7.5, 2.5, 7.5, 17.5)
                 for l, u in [(-7.5, -6), (2.5, 6), (12.5, 10), (22.5, 30)]]
        script = """
            import {sampleGirdle} from './src/human/shoulder.js'
            console.log(JSON.stringify(JSON.parse(process.argv[1]).map(p=>sampleGirdle(...p))))
        """
        samples = json.loads(subprocess.check_output(
            ["node", "--input-type=module", "-e", script, json.dumps(cases)],
            cwd=Path(__file__).resolve().parents[2], text=True))
        errors = []
        for (r, l, u), row in zip(cases, samples, strict=True):
            ref, _ = pose(r, 0, 4)
            pos, rot = pose(r, l, u)
            diff = rot * neutral.inv() * Rotation.from_rotvec(row[3:]).inv()
            errors.append([1000 * np.linalg.norm(pos - ref - row[:3]),
                           np.degrees(diff.magnitude())])
        peak = np.max(errors, axis=0)
        print(len(cases), "off-grid cases, peak error [mm, deg]", peak)
        if not np.all(peak < [0.25, 0.1]):
            raise ValueError("Shoulder interpolation regression")
        return

    rows = []
    for retract in axes[0]:
        ref, _ = pose(retract, 0, 4)
        for lift in axes[1]:
            for upward in axes[2]:
                pos, rot = pose(retract, lift, upward)
                # OpenSim axes: anterior, superior, right. Delta from neutral
                # for rotation and from this retraction's baseline for GH.
                delta = (rot * neutral.inv()).as_rotvec()
                row = np.r_[pos - ref, delta]
                if not np.isfinite(row).all():
                    raise ValueError("Invalid shoulder pose")
                rows.append([round(float(v), 8) for v in row])
    return dict(schema="motionlab.girdle/1", model=digest, shift=shift,
                axes=axes, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("upstream", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--check", action="store_true", help="Verify the installed chart using Node")
    args = parser.parse_args()
    if args.check:
        export(args.upstream.resolve(), check=True)
        raise SystemExit(0)
    if args.output is None:
        parser.error("supply an output file or --check")
    result = export(args.upstream.resolve())
    args.output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    print(len(result["rows"]), "assembled shoulder poses")
