"""Verify the frozen Zenodo record and inventory it without extracting any trials."""

import argparse, hashlib, json, stat, zipfile
from pathlib import Path, PurePosixPath

RECORDS = {
    "18399031": {
        "01_participant_metadata.zip": "394dda1748369c139bd9d2d5b86b8268",
        "02_marker_based_data.zip": "b86d930761d3cd85105376559f6e1880",
    },
    "19720803": {
        "01_participant_metadata.zip": "394dda1748369c139bd9d2d5b86b8268",
        "02_markerbased_data.zip": "6438a2afd60c71f6ec6b07fd0a0f60e2",
    },
}


def inspect(path, expected):
    md = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as raw:
        for chunk in iter(lambda: raw.read(1 << 20), b""):
            md.update(chunk)
            sha.update(chunk)
        if md.hexdigest() != expected:
            raise ValueError("published checksum mismatch")
        raw.seek(0)
        members = set()
        c3d = trc = squats = 0
        count = 0
        with zipfile.ZipFile(raw) as z:
            for item in z.infolist():
                key = PurePosixPath(item.filename.replace("\\", "/"))
                normalized = key.as_posix().casefold()
                if (
                    not key.parts
                    or key.is_absolute()
                    or ".." in key.parts
                    or ":" in normalized
                    or normalized in members
                    or item.flag_bits & 1
                    or stat.S_ISLNK(item.external_attr >> 16)
                ):
                    raise ValueError("ambiguous archive")
                members.add(normalized)
                if (
                    item.is_dir()
                    or "__macosx" in normalized.split("/")
                    or key.name.startswith("._")
                ):
                    continue
                count += 1
                if key.suffix.lower() in (".c3d", ".trc"):
                    if item.file_size < 512:
                        raise ValueError("truncated motion")
                    if key.suffix.lower() == ".c3d":
                        c3d += 1
                    else:
                        trc += 1
                        squats += int(key.name == "Squat.trc")
            if count == 0:
                raise ValueError("empty archive")
            if z.testzip() is not None:
                raise ValueError("CRC error")
    return dict(
        md5=md.hexdigest(),
        sha256=sha.hexdigest(),
        files=count,
        c3d=c3d,
        trc=trc,
        squat_trc=squats,
    )


def audit(root):
    current = RECORDS["18399031"]
    if (root / "02_markerbased_data.zip").exists():
        raise ValueError("isolate newer record first")
    result = {
        name: inspect(root / name, expected) for name, expected in current.items()
    }
    optical = result["02_marker_based_data.zip"]
    if (optical["trc"], optical["squat_trc"], optical["c3d"]) != (99, 19, 0):
        raise ValueError("missing optical files")
    return dict(record="18399031", assets=result, approved_for_training=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(RECORDS if args.folder is None else audit(args.folder), indent=2))
