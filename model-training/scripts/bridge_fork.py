"""One-window step refinement at the same captured state, isolated from training."""

import argparse
import json
from copy import copy, deepcopy
from pathlib import Path

import numpy as np
from body_checkpoint import checksum, identity
from bridge_pair import row, write
from rib_backward import DiscreteTrial


def compatible(s, target, ms):
    # Only for this offline fixture. Keep the source untouched and never persist
    # the converted record. Normal env.reset still rejects cross-rate snapshots.
    if ms not in (0.25, 0.5) or s["config"] != [
        "bridge",
        "stand",
        ms,
        200,
        "girdle",
        "rib-v1",
        "linear",
        "rib-discrete-v1",
    ]:
        raise ValueError("fixture config")
    if checksum(s["state"]) != s["hash"]:
        raise ValueError("source task")
    body = s["state"]["body"]
    data = body["data"]
    index = s["state"]["elapsed"]
    if checksum(data) != body["checksum"] or index * round(10 / ms) != data["step"]:
        raise ValueError("source snapshot")
    expected = list(target.config)
    expected[2] = ms
    if expected != s["config"]:
        raise ValueError("target config")
    m = copy(target.m)
    m.opt.timestep = ms * 0.001
    if identity(m, target.session.live) != data["model"]:
        raise ValueError("different physical model")
    trial = deepcopy(s)
    trial["config"] = list(target.config)
    n = trial["state"]["body"]
    # Map the integer solver tick at unchanged physical time. The recorded
    # quadrature rows retain the original sample counts and are never rescored.
    n["data"]["step"] = index * target.session.live.repeat
    n["data"]["model"] = identity(target.m, target.session.live)
    n["checksum"] = checksum(n["data"])
    trial["hash"] = checksum(trial["state"])
    return trial


def swap(folder):
    """Factorial at 920 ms. Exchange only the next control at each fixed state."""
    results = []
    for ms in (0.5, 0.25):
        e = DiscreteTrial(ms=ms, task="bridge", posture="girdle", horizon=200)
        try:
            e.reset(seed=7)
            for src in (0.5, 0.25):
                snap = json.loads((folder / f"state-{src}-92.json").read_text())
                state = snap if src == ms else compatible(snap, e, src)
                with np.load(folder / f"closed-{src}.npz") as z:
                    expected = z["obs"][92]
                for donor in (0.5, 0.25):
                    o, _ = e.reset(seed=7, options={"checkpoint": state})
                    np.testing.assert_array_equal(o, expected)
                    with np.load(folder / f"closed-{donor}.npz") as z:
                        np.testing.assert_array_equal(z["names"], e.session.names)
                        np.testing.assert_array_equal(z["bias"], e.bias)
                        cmd = z["commands"][92]
                    _, _, _, _, info = e.step(cmd)
                    results.append(
                        {
                            "source": src,
                            "donor": donor,
                            "ms": ms,
                            "stop_ms": e.session.clock.steps * ms,
                            "reason": info["reason"],
                            "valid": info["valid_transition"],
                            "end_right_mm": e.session.clock.gaps[1],
                            "rejected_right_mm": info.get("failure", {}).get(
                                "candidate_gap_mm", [None, None]
                            )[1],
                        }
                    )
                    print(results[-1], flush=True)
        finally:
            e.close()
    write(folder / "swap.json", results)


def run(folder, ms):
    target = 0.25 if ms == 0.5 else 0.5
    ref = json.loads((folder / f"closed-{ms}.json").read_text())
    with np.load(folder / f"closed-{ms}.npz") as z:
        obs = z["obs"]
        commands = z["commands"]
        bias = z["bias"]
        names = z["names"]
    envs = [
        DiscreteTrial(ms=h, task="bridge", posture="girdle", horizon=200)
        for h in (ms, target)
    ]
    rows = []
    try:
        for e in envs:
            e.reset(seed=7)
        for tick in (20, 40, 60, 75, 80, 85, 90, 91, 92, 110, 130, 150, 160, 161):
            if tick >= len(commands):
                continue
            snap = json.loads((folder / f"state-{ms}-{tick}.json").read_text())
            record = {"start_ms": tick * 10, "source": ms}
            origin = None
            for k, e in zip(("native", "alternate"), envs, strict=True):
                state = snap if k == "native" else compatible(snap, e, ms)
                o, _ = e.reset(seed=7, options={"checkpoint": state})
                np.testing.assert_array_equal(o, obs[tick])
                np.testing.assert_array_equal(bias, e.bias)
                np.testing.assert_array_equal(names, e.session.names)
                # Confirm all physical fields in full precision after round trip.
                fields = e.checkpoint()["state"]["body"]["data"]
                for field in (
                    "integration",
                    "act",
                    "fiber",
                    "shoulders",
                    "knee_velocity_solve",
                ):
                    for a, b in zip(
                        fields[field], snap["state"]["body"]["data"][field], strict=True
                    ):
                        np.testing.assert_array_equal(a, b)
                end, _, _stop, _cut, info = e.step(commands[tick])
                r = {
                    "ms": e.m.opt.timestep * 1000,
                    "reason": info["reason"],
                    "valid": info["valid_transition"],
                    "stop_ms": e.session.clock.steps * e.m.opt.timestep * 1000,
                }
                if r["valid"]:
                    x = row(e, info)
                    r.update(
                        drop_mm=x[1],
                        spine_deg=x[4],
                        left_mm=x[6],
                        right_mm=x[7],
                        support_N=x[11],
                        peak_J=e.surface.peak,
                    )
                    if origin is not None:
                        r["activation_rms"] = float(
                            np.sqrt(np.mean((origin[271:709] - end[271:709]) ** 2))
                        )
                        r["max_speed_delta"] = float(
                            np.max(abs(origin[142:271] - end[142:271]))
                        )
                    origin = end
                if k == "native":
                    if r["valid"]:
                        np.testing.assert_array_equal(end, obs[tick + 1])
                        np.testing.assert_allclose(
                            x[:16], ref["trace"][tick][:16], atol=1e-8, rtol=0
                        )
                    elif (
                        r["reason"] != ref["reason"]
                        or abs(r["stop_ms"] - ref["stop_ms"]) > 1e-6
                    ):
                        raise ValueError("replay")
                record[k] = r
            rows.append(record)
            print(record, flush=True)
            write(folder / f"fork-{ms}.json", rows)
    finally:
        for e in envs:
            e.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--swap", action="store_true")
    mode.add_argument("--ms", type=float, choices=[0.5, 0.25])
    a = p.parse_args()
    if a.swap:
        swap(a.folder)
    else:
        run(a.folder, a.ms)
