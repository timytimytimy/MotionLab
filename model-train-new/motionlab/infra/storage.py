"""Bounded, atomic writes on a shared local volume. No data discovery or eviction."""

from contextlib import contextmanager
import errno
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
from tempfile import NamedTemporaryFile

GiB = 1 << 30


class InsufficientSpace(OSError):
    def __init__(self, text):
        super().__init__(errno.ENOSPC, text)


def safe_file(path):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        raise ValueError(f"Not a private regular file: {path}")
    return st


def digest(path):
    safe_file(path)
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def directory_sync(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def exclusive(path, *, wait=True):
    fd = os.open(path, os.O_NOFOLLOW | os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.fstat(fd).st_nlink != 1 or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Unsafe reservation lock")
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        yield
    finally:
        os.close(fd)


def check_space(directory, required, reserve):
    if required < 0 or reserve < 0:
        raise ValueError("Invalid disk reservation")
    free = shutil.disk_usage(directory).free
    if free < required + reserve:
        raise InsufficientSpace(
            f"{directory}: free={free}, write={required}, reserve={reserve}"
        )
    return free


class _Writer:
    """No fileno passthrough: numpy/torch must not bypass the byte ceiling."""

    def __init__(self, stream, limit):
        self.stream, self.limit = stream, limit

    def read(self, n=-1):
        return self.stream.read(n)

    def tell(self):
        return self.stream.tell()

    def seek(self, offset, whence=0):
        pos = self.stream.seek(offset, whence)
        if pos > self.limit:
            raise InsufficientSpace("Output exceeded reservation")
        return pos

    def write(self, data):
        if self.tell() + memoryview(data).nbytes > self.limit:
            raise InsufficientSpace("Output exceeded reservation")
        return self.stream.write(data)

    def flush(self):
        self.stream.flush()


def footprint(directory):
    """Count only this run, including interrupted partials, never follow links."""
    total = 0
    for root, dirs, files in os.walk(directory, followlinks=False, onerror=_raise):
        for name in dirs:
            p = Path(root, name)
            if p.is_symlink() or p.is_mount():
                raise ValueError(f"Unexpected mount or symlink {p}")
        for name in files:
            total += safe_file(Path(root, name)).st_size
    return total


def _raise(exc):
    raise exc


class Budget:
    """Serialize cooperating writers, reserve for the full temporary file, fail closed."""

    def __init__(self, root, *, reserve=10 * GiB, limit=4 * GiB):
        root = Path(root).absolute()
        if root != root.resolve() or not root.is_dir() or min(reserve, limit) <= 0:
            raise ValueError("Need a private directory and positive budgets")
        self.root, self.reserve, self.limit = root, reserve, limit
        self.lock = root.parent / ".motionlab-write.lock"

    def check(self, size):
        free = check_space(self.root, size, self.reserve)
        used = footprint(self.root)
        if used + size > self.limit:
            raise InsufficientSpace(
                f"Run cap {self.limit}, current {used}, requested {size}"
            )
        return dict(free=free, used=used, requested=size)

    def publish(self, name, limit, emit, *, validate=None, replace=False):
        if (
            not name
            or Path(name).name != name
            or name in (".", "..")
            or limit < 1
            or self.root.resolve() != self.root
        ):
            raise ValueError("Expected a single output filename and positive size")
        dest = self.root / name
        with exclusive(self.lock):
            self.check(limit)
            if dest.exists() or dest.is_symlink():
                safe_file(dest)
                if not replace:
                    raise FileExistsError(dest)
            with NamedTemporaryFile(
                dir=self.root, prefix=".write-", delete=False
            ) as out:
                tmp = Path(out.name)
                try:
                    emit(_Writer(out, limit))
                    out.flush()
                    os.fsync(out.fileno())
                    if not 0 < safe_file(tmp).st_size <= limit:
                        raise ValueError("Unexpected write size")
                    if validate is not None:
                        validate(tmp)
                    checksum = digest(tmp)
                    check_space(self.root, 0, self.reserve)
                    if replace:
                        tmp.replace(dest)
                    else:
                        os.link(tmp, dest)
                        tmp.unlink()
                    directory_sync(self.root)
                    return checksum
                finally:
                    tmp.unlink(missing_ok=True)
