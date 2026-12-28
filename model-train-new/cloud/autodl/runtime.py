"""Bundle the installed Python + training dependencies, without any home directory.

Run on the configured AutoDL host. Publish only to the owner's mounted file
storage. Save neither /root, SSH state, Jupyter settings nor a pip cache.
"""

import argparse
import hashlib
import os
import sys
import tarfile
from pathlib import Path

# This targets the Linux CPython 3.12 / torch 2.8 cu128 training image. Do
# not capture arbitrary packages, shell state, credentials, .pth or dotfiles.
MODULES = [
    "torch",
    "nvidia",
    "triton",
    "torchgen",
    "functorch",
    "sympy",
    "mpmath",
    "networkx",
    "filelock",
    "numpy",
    "numpy.libs",
    "cffi",
    "_cffi_backend*.so",
    "pycparser",
    "fsspec",
    "typing_extensions.py",
    "jinja2",
    "markupsafe",
    "packaging",
    "psutil",
    "setuptools",
    "pkg_resources",
    "more_itertools",
    "matplotlib",
    "mpl_toolkits",
    "contourpy",
    "cycler",
    "dateutil",
    "fontTools",
    "kiwisolver",
    "PIL",
    "pillow.libs",
    "pyparsing",
    "six.py",
    "tqdm",
    "yaml",
    "google",
]
LAYERS = ("linux", "pkgs")
FORBIDDEN = {"__pycache__", ".ssh", ".aws", "sitecustomize.py", "usercustomize.py"}


def include(item):
    if any(p in FORBIDDEN for p in Path(item.name).parts):
        return None
    if item.name.endswith((".pyc", ".pyo", ".pth")):
        return None
    if item.issym() and os.path.isabs(item.linkname):
        raise ValueError(f"Absolute symlink in bundle: {item.name}")
    if item.isfile() or item.isdir() or item.islnk() or item.issym():
        item.uid = item.gid = 0
        item.uname = item.gname = ""
        return item
    raise ValueError(f"Unsupported member {item.name}")


def inputs(prefix, project):
    lib = prefix / "lib"
    stdlib = lib / "python3.12"
    packages = stdlib / "site-packages"
    yield prefix / "bin/python3.12"
    yield from sorted(lib.glob("*.so*"))
    yield prefix / "include/python3.12"
    for path in sorted(stdlib.iterdir()):
        if path != packages and not path.name.startswith("."):
            yield path
    for glob in MODULES:
        yield from sorted(packages.glob(glob))
    dists = {name.split(".")[0].lower() for name in MODULES}
    dists.update(["pillow", "python_dateutil", "pyyaml"])
    for path in sorted(packages.glob("*.dist-info")):
        if path.name.split("-")[0].lower() in dists or path.name.startswith("nvidia_"):
            yield path
    for name in LAYERS:
        path = project / name
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"Missing isolated dependency layer {name}")
        yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12) or sys.platform != "linux":
        raise RuntimeError("Use the verified AutoDL Linux Python 3.12 base")
    prefix = Path(sys.base_prefix)
    root = Path.cwd()
    if not os.path.ismount("/root/autodl-tmp") or not root.is_relative_to(
        "/root/autodl-tmp"
    ):
        raise ValueError("Create the archive on the data disk")
    if not args.out.resolve().is_relative_to(root):
        raise ValueError("Output must be inside project")
    os.umask(0o077)
    with tarfile.open(args.out, "x:gz", compresslevel=1) as archive:
        for path in inputs(prefix, root):
            base = prefix if path.is_relative_to(prefix) else root
            archive.add(path, "runtime/" + str(path.relative_to(base)), filter=include)
    with args.out.open("rb") as f:
        print(hashlib.file_digest(f, "sha256").hexdigest(), args.out.name)


if __name__ == "__main__":
    main()
