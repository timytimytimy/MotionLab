"""Offline reconciliation against Hugging Face's public file metadata only."""

import json
import sys
from pathlib import Path

from w0_check import BASE, indices, manifest_report

DATA_SHA = "c3327a8013bf5213d0afe736f68b6393da10d84a"


def catalog(info):
    if info["sha"] != DATA_SHA or info["id"] != "amathislab/musclemimic-retargeted":
        raise ValueError("unrecognized source")
    remote = {r["rfilename"] for r in info["siblings"]}
    files = indices()
    missing = {str(p.relative_to(BASE.resolve())) for p in files} - remote
    if missing:
        raise ValueError(f"{len(missing)} absent from catalog")
    return dict(
        **manifest_report(),
        dataset_rev=info["sha"],
        matched=len(files),
        gated=info["gated"],
        local_files=sum(p.is_file() for p in files),
    )


if __name__ == "__main__":
    print(json.dumps(catalog(json.loads(Path(sys.argv[1]).read_text())), indent=2))
