"""Store a private, versioned run on the owner's AutoDL regional file store."""

import argparse
import hashlib
import os
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

SHARE = Path("/root/autodl-fs")
SSD = Path("/root/autodl-tmp")
LIMIT = 16_000_000_000  # Keep additional headroom below the 20 GB free tier.


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_verified(src, target, checksum):
    if target.is_symlink():
        raise ValueError(f"Unexpected symlink: {target}")
    if target.exists() and digest(target) == checksum:
        print("reused", target.name, flush=True)
        return
    if shutil.disk_usage(SHARE).used + src.stat().st_size > LIMIT:
        raise RuntimeError("Stop before writing into paid capacity")
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        shutil.copyfile(src, tmp)
        if digest(tmp) != checksum:
            raise ValueError("Upload checksum mismatch")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print("verified", target.name, src.stat().st_size, flush=True)


def bundle(
    out,
    scripts,
    checkpoint,
    student,
    *,
    geometry=Path("geometric-only.csv"),
    certificates=Path("certificates.csv"),
):
    # All data is private. Do not include a home directory, caches or logs.
    assets = (
        "train.py",
        "configs/defaults.toml",
        "motionlab/infra/tree.cu",
        "motionlab/infra/warp_factor.cu",
        "motionlab/infra/native_eval.c",
        "motionlab/infra/native_batch.c",
        "motionlab/data/student_data.json",
        "motionlab/body/omit.txt",
    )
    for filename in (
        *assets,
        "motionlab/experiments/benchmark.py",
        "motionlab/experiments/pipeline.py",
        "motionlab/experiments/cli.py",
        "motionlab/experiments/settings.py",
        "motionlab/evaluation/native_eval.py",
    ):
        if not Path(filename).is_file() or Path(filename).is_symlink():
            raise ValueError(f"Missing deployment source {filename}")
    extra = {}
    if checkpoint:
        from motionlab.experiments.checkpoints import phase_inputs, read_resume

        config = read_resume(checkpoint, metadata_only=True)["settings"]
        if digest(student) != config["student"]:
            raise ValueError("Checkpoint requires its original Student")
        extra = phase_inputs(config, geometry, certificates)
    with tarfile.open(out, "x:gz", compresslevel=1) as f:

        def add(path, name):
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Cannot archive {path}")
            f.add(path, name, recursive=False)

        add(student, "student.pt")
        add(scripts / "activate.sh", "env.sh")
        add(scripts / "check.py", "check.py")
        for script in ("activate.sh", "check.py", "publish.py", "restore.sh"):
            add(scripts / script, f"cloud/autodl/{script}")
        if checkpoint:
            add(checkpoint, "resume.pt")
        for name, path in extra.items():
            add(path, name)
        for name in assets:
            add(Path(name), name)
        for pat in [
            "motionlab/*.py",
            "motionlab/*/*.py",
            "motionlab/infra/*.metal",
            "web/web-*.npz",
            "reset/*.npz",
        ]:
            for p in sorted(Path.cwd().glob(pat)):
                add(p, str(p.relative_to(Path.cwd())))


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("release")
    arg.add_argument("--checkpoint", type=Path)
    arg.add_argument("--student", type=Path, default=Path("student.pt"))
    arg.add_argument("--geometry", type=Path, default=Path("geometric-only.csv"))
    arg.add_argument("--certificates", type=Path, default=Path("certificates.csv"))
    arg.add_argument(
        "--current", action="store_true", help="Promote after restore test"
    )
    opts = arg.parse_args()
    os.umask(0o077)
    root = Path.cwd()
    if not (
        re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,87}", opts.release)
        and os.path.ismount(SHARE.resolve())
        and os.path.ismount(SSD)
        and root.is_relative_to(SSD)
        and root.stat().st_dev == SSD.stat().st_dev != SHARE.stat().st_dev
    ):
        raise ValueError("Verify data disk, separate file storage and release name")
    dest = SHARE / "MotionLab"
    objects = dest / "objects"
    release = dest / "releases" / opts.release
    for directory in (dest, objects, release.parent):
        if directory.is_symlink():
            raise ValueError(f"Unexpected symlink: {directory}")
        directory.mkdir(exist_ok=True)
    if opts.current:
        if not (release / "sha256").is_file():
            raise ValueError("Publish the release first")
        with NamedTemporaryFile(mode="w", dir=dest, delete=False) as f:
            f.write(opts.release + "\n")
        Path(f.name).replace(dest / "current")
        return
    scripts = Path(__file__).resolve().parent
    if release.exists():
        raise FileExistsError(release)
    runtime = root / "runtime.tar.gz"
    if runtime.is_file():
        actual = digest(runtime)
        if actual != Path("runtime.sha256").read_text().split()[0]:
            raise RuntimeError("Incomplete runtime")
    else:
        previous = (root / ".restored").read_text().strip()
        if not re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9._-]{0,87}", previous):
            raise ValueError("Invalid prior release")
        pairs = (release.parent / previous / "sha256").read_text().splitlines()
        (actual,) = [v.split()[0] for v in pairs if v.endswith("  runtime")]
        if not re.fullmatch("[a-f0-9]{64}", actual):
            raise ValueError("Invalid runtime reference")
        runtime = objects / (actual + ".tar.gz")
        if not runtime.is_file() or digest(runtime) != actual:
            raise ValueError("Missing or corrupt shared runtime")
    project = root / (opts.release + ".tar.gz")
    bundle(
        project,
        scripts,
        opts.checkpoint,
        opts.student,
        geometry=opts.geometry,
        certificates=opts.certificates,
    )
    contents = [(runtime, actual, "runtime"), (project, digest(project), "project")]
    for src, checksum, _ in contents:
        if src.parent == objects:
            continue
        copy_verified(src, objects / (checksum + ".tar.gz"), checksum)
    restore = scripts / "restore.sh"
    copy_verified(restore, dest / "restore.sh", digest(restore))
    release.mkdir()
    (release / "sha256").write_text(
        "".join(f"{h}  {name}\n" for _, h, name in contents)
    )
    print("Release ready for restoration:", opts.release)


if __name__ == "__main__":
    main()
