"""Run the approved single pilot through the ordinary track entry; close by manifest."""

import argparse
import json
import os
import platform
import subprocess
from pathlib import Path

from motionlab.experiments.cli import main
from motionlab.infra.storage import digest, directory_sync

OPTIONS = "--updates 20 --lanes 40 --threads 4 --epochs 2 --horizon 128 --seed 7 --no-adaptive --lattice-learn both --candidates 200 --device native --control-ms 40 --reset-activation zero --training-stop markers --training-score kinesis --decisions-per-batch 2048 --policy-device mps --microbatch 16".split()
REFERENCES = "runs/teacher-balanced-pilot-10"
INPUTS = {
    REFERENCES
    + "/catalogue.json": "f703d115ff70dc6d867aaa8e209281ef36e3064acea7ee3475d3d6b7fcbaa3c6",
    REFERENCES
    + "/recipe.json": "c2edd231adac93f54da86cc7f10b9814b07576d83df5e4178413cc88978a1e86",
    "runs/experiments/65/donor/knee.npz": "7eba322655bb341abd9a5a04bdde5a811efbc2702f437c17d6472b364a22723a",
}


def close(out, commit, *, command=None, expected_updates=20):
    def load(name):
        return json.loads((out / name).read_text())

    info, summary, idx = map(load, ("config.json", "summary.json", "rolling.json"))
    checks = sorted(set(range(0, expected_updates + 1, 5)) | {expected_updates})
    final = summary["evaluations"][-1]
    if (
        expected_updates < 1
        or summary["updates"] != expected_updates
        or summary["decisions"] != 2048 * expected_updates
        or not summary["verified"]
        or [p["step"] for p in summary["evaluations"]] != checks
        or any(p["cases"] != 10 for p in summary["evaluations"])
        or idx["saved"][-1]["step"] != expected_updates
        or idx["saved"][-1]["sha256"] != summary["policy"]
        or (out / ".active").exists()
    ):
        raise ValueError("Incomplete pilot; preserve all outputs")
    # Convert only this run's verified rolling generations to the names
    # understood by the common retirement tool. No inputs are eligible.
    mapping = {}
    for item in idx["saved"]:
        name = item["name"]
        if (
            name != f"resume-{item['step']:09}.pt"
            or digest(out / name) != item["sha256"]
        ):
            raise ValueError("Unknown rolling checkpoint")
        dest = (
            "policy.pt"
            if item["step"] == expected_updates
            else f"step{item['step']}.pt"
        )
        if (out / dest).exists():
            raise FileExistsError(dest)
        mapping[name] = dest
    protect = idx["best"]
    decision = dict(
        closed=True,
        dependencies_checked=True,
        revision=commit,
        command=command
        or "python -m motionlab.experiments.studies.tracking_population.run --out <new-run>",
        inputs=INPUTS,
        environment={
            **{k: info[k] for k in ("torch", "mujoco", "numpy")},
            "python": platform.python_version(),
            "machine": platform.machine(),
        },
        seed=info["options"]["seed"],
        decision="adopt" if protect else "reject",
        best=mapping.get(protect),
        protect=[],
        outputs={mapping[i["name"]]: i["sha256"] for i in idx["saved"]},
        conclusion=(
            f"Strict 40 ms zero {final.get('strict_zero40', final['strict40'])}/10, recruited {final['strict_recruited40']}/10, "
            f"reached and returned with {info['options']['reset_activation']} {final['returned']}/10. Any survival only qualifies for further review. "
            "Independent pilot. No downstream checkpoint consumers."
        ),
    )
    for src, dest in mapping.items():
        (out / src).rename(out / dest)
    with (out / "decision.json").open("x") as f:
        json.dump(decision, f, indent=2)
    directory_sync(out)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=os.getenv("EXPERIMENT_OUT"))
    parser.add_argument("--resume", action="store_true")
    opts = parser.parse_args()
    if opts.out is None or any(digest(Path(p)) != v for p, v in INPUTS.items()):
        raise ValueError("Expected approved pilot and fresh output directory")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    status = main(
        [
            "track",
            REFERENCES,
            str(opts.out),
            *OPTIONS,
            *(["--resume"] if opts.resume else []),
        ]
    )
    if status:
        raise RuntimeError("Tracking did not finish")
    close(opts.out, revision)


if __name__ == "__main__":
    run()
