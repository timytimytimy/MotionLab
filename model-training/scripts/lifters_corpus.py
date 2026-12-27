"""Group-wise data split, admission and matched-budget BC for the pilot."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from lifters_direct import fit_direct
from lifters_rebase import direct_input
from web_ppo import EndToEnd, body_context, fingerprint, load, model_id, setup

TRAIN = ("520-30", "280-15", "400-30", "520-15")
TEST = ("280-30", "400-15")


def validate_pair(r, failed, passed):
    # A fall or an exhausted budget is evidence. Invalid physics is not.
    stop = r["stop"]
    if not 0 < stop < 300 or not 0 <= r["start"] < stop:
        raise ValueError("bad branch time")
    if (
        failed.ndim != 2
        or failed.shape[1] != 10
        or not 0 < len(failed) <= 300 - stop
        or not np.isfinite(failed).all()
    ):
        raise ValueError("missing counterfactual")
    if not (failed[:, 9] == 1).all() or failed[:, 8].any() or failed[:-1, 7].any():
        raise ValueError("invalid or successful student")
    outcome = (
        "fall" if failed[-1, 7] else "timeout" if len(failed) == 300 - stop else None
    )
    if not outcome or r.get("baseline") != outcome:
        raise ValueError("student failure not demonstrated")
    if (
        passed.ndim != 2
        or passed.shape[1] != 10
        or not 0 < len(passed) <= 300 - stop
        or not np.isfinite(passed).all()
    ):
        raise ValueError("bad replay")
    if (
        not (passed[:, 9] == 1).all()
        or passed[:, 7].any()
        or passed[:-1, 8].any()
        or not passed[-1, 8]
        or passed[-1, 5] < 50
        or r["score"] <= r["anchor"]
    ):
        raise ValueError("bad recovery")


def admit(d, names):
    expected = model_id()
    if "web_subject" in d:
        from web_body import tag, verified_subject

        body = verified_subject(d)
        if "ablation" in body:
            raise ValueError("diagnostic reset only")
        if expected == "lai140-glmax2-lifters-v1":
            expected += tag(body)
        if (
            d["physical"].shape != (len(d["x"]), 2141)
            or not np.isfinite(d["physical"]).all()
            or d["context"].shape != (6,)
            or not np.isfinite(d["context"]).all()
        ):
            raise ValueError("invalid physical observation")
    if str(d["knee_model"]) != expected or int(d.get("hip_spacing_pct", 100)) != 100:
        raise ValueError("physical profile mismatch")
    np.testing.assert_array_equal(d["names"], names)
    x, u = d["x"], d["u"]
    if (
        not len(x)
        or u.shape != (len(x), 438)
        or not np.isfinite(x).all()
        or not np.all((u >= 0) & (u <= 1))
    ):
        raise ValueError("invalid labels")
    if "metadata" in d:
        r = json.loads(str(d["metadata"]))
        z = d["metrics"]
        if "student_metrics" not in d:
            raise ValueError("unpaired augmentation, not a rescue")
        validate_pair(r, d["student_metrics"], z)
        prefix = d["prefix"]
        if (
            len(z) != len(x)
            or x.shape[1] != 2692
            or prefix.shape != (r["stop"], 438)
            or not np.all((prefix >= 0) & (prefix <= 1))
        ):
            raise ValueError("bad correction shape")
        stance, goal = r["stance"], r["goal"]
    else:
        if (
            str(d["reason"]) != "recovered"
            or d["lock"] < 50
            or d["contact"] != "mesh-normal-v2"
            or len(d["qpos"]) != len(x) + 1
        ):
            raise ValueError("unverified trajectory")
        stance, goal = str(d["stance"]), int(d["goal_mm"])
        if (
            not np.isfinite(d["qpos"]).all()
            or not np.isfinite(d["depth"]).all()
            or len(d["depth"]) != len(x)
            or d["depth"].max() < goal
        ):
            raise ValueError("bad nominal replay")
        r = {}
    if stance not in TRAIN:
        raise ValueError("held-out condition")
    return stance, goal, r


def build(a):
    torch.set_num_threads(1)
    ck = load(a.source)
    if ck.get("observation") != "wrap64":
        raise ValueError("observation")
    paths = [*a.base, *a.more, *a.correction]
    records = []
    xs = []
    ys = []
    seen = set()
    contexts = {}
    for i, path in enumerate(paths):
        key = fingerprint(path)
        with np.load(path) as d:
            stance, g, r = admit(d, ck["names"])
            uid = hashlib.sha256(d["x"].tobytes() + d["u"].tobytes()).hexdigest()
            if uid in seen:
                raise ValueError("duplicate state-action trajectory")
            seen.add(uid)
            if bool(r) != (i >= len(a.base) + len(a.more)):
                raise ValueError("wrong stratum")
            if "web_subject" in d:
                ctx = torch.tensor(d["context"]).expand(len(d["x"]), -1)
                # Keep the measured channels for auditing, never mix them with
                # the legacy projection expected by this student's encoder.
                x = direct_input(torch.from_numpy(d["x"]), ctx)
            if r:
                if (r["parent"], stance, g, str(d["knee_model"])) not in {
                    (s["sha"], s["stance"], s["goal"], s["physics_profile"])
                    for s in records
                    if not s["recovery"]
                }:
                    raise ValueError("different split")
                if "web_subject" not in d:
                    x = torch.from_numpy(d["x"]).double()
            elif "web_subject" not in d:
                if stance not in contexts:
                    t = setup(g, stance)
                    try:
                        t.env.reset(seed=7)
                        contexts[stance] = body_context(t.env, g)
                    finally:
                        t.env.close()
                ctx = contexts[stance].clone()
                ctx[:, -1] = g / 1000
                x = direct_input(torch.from_numpy(d["x"]), ctx.expand(len(d["x"]), -1))
            xs.append(x)
            ys.append(torch.from_numpy(d["u"]).double())
            records.append(
                {
                    "sha": key,
                    "physics_profile": str(d["knee_model"]),
                    "stance": stance,
                    "goal": g,
                    "rows": len(x),
                    "recovery": r,
                }
            )
    base = sum(map(len, xs[: len(a.base)]))
    x, y = torch.cat(xs), torch.cat(ys)
    with torch.no_grad():
        if base != 534:
            raise ValueError("baseline")
        torch.testing.assert_close(
            EndToEnd(ck["state"], 0.001)(x[:base])[0].mean, y[:base], atol=1e-9, rtol=0
        )
    a.out.mkdir(exist_ok=False)
    for key, count in [("A", 2), ("B", 2 + len(a.more)), ("C", len(xs))]:
        if key not in a.arms:
            continue
        if (key != "A" and not a.more) or (key == "C" and not a.correction):
            raise ValueError("empty stratum")
        n = sum(map(len, xs[:count]))
        lineage = records[:count]
        torch.manual_seed(a.seed)
        start = time.monotonic()
        opts = argparse.Namespace(**vars(a))
        opts.out = a.out / (key + ".pt")
        fit_direct(opts, ck, x[:n], y[:n], n, budget=a.budget, lineage=lineage)
        manifest = {
            "gradient_only": a.gradient_only,
            "device": a.device,
            "codes": a.codes,
            "readout_ridge": a.readout_ridge,
            "arm": key,
            "source": fingerprint(a.source),
            "budget": a.budget,
            "seed": a.seed,
            "epochs": a.epochs,
            "seconds": time.monotonic() - start,
            "train": lineage,
            "test": TEST,
        }
        (a.out / (key + ".json")).write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--base", type=Path, nargs=2, required=True)
    cli.add_argument("--more", type=Path, nargs="*", default=[])
    cli.add_argument("--correction", type=Path, nargs="*", default=[])
    cli.add_argument("--arms", nargs="+", choices=list("ABC"), default=list("ABC"))
    cli.add_argument("--gradient-only", action="store_true")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--readout-ridge", type=float, default=1e-8)
    cli.add_argument("--codes", type=float, default=8.0)
    cli.add_argument("--epochs", type=int, default=3)
    cli.add_argument("--budget", type=int, default=1344)
    cli.add_argument("--ridge", type=float, default=1e-8)
    cli.add_argument("--seed", type=int, default=7)
    build(cli.parse_args())
