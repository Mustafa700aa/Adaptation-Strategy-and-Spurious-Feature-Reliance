"""Atomic local file operations with verification helpers.

Writes go to a temporary file in the same directory, are flushed and
fsynced, then renamed over the destination. Directory fsync is
best-effort (not available on all platforms). These primitives are for
LOCAL storage; Drive persistence uses the staging/commit-marker protocol
in ``wb_adapt.storage.artifacts`` because Drive FUSE atomicity is never
assumed.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

_HASH_CHUNK = 1024 * 1024


class AtomicWriteError(Exception):
    """Raised when an atomic write cannot be completed or verified."""


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Directory fsync is unsupported on some platforms/filesystems.
        pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Stream a file and return its SHA-256 hex digest (constant memory)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: str | Path, data: bytes, *, verify: bool = True) -> str:
    """Write bytes atomically; returns the SHA-256 of the written content."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    if verify:
        got = sha256_bytes(data)
        if sha256_file(path) != got:
            raise AtomicWriteError(f"verification failed after atomic write: {path}")
    return sha256_bytes(data)


def atomic_write_text(path: str | Path, text: str, *, verify: bool = True) -> str:
    return atomic_write_bytes(path, text.encode("utf-8"), verify=verify)


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def atomic_write_json(path: str | Path, obj: Any, *, verify: bool = True) -> str:
    return atomic_write_text(path, canonical_dumps(obj), verify=verify)


def read_json_verified(
    path: str | Path, expected_sha256: str | None = None
) -> tuple[Any, str]:
    """Read a JSON file; optionally verify its SHA-256 first."""
    path = Path(path)
    actual = sha256_file(path)
    if expected_sha256 is not None and actual != expected_sha256:
        raise AtomicWriteError(
            f"hash mismatch reading {path}: {actual} != expected {expected_sha256}"
        )
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh), actual


def free_bytes(path: str | Path) -> int:
    """Free bytes available on the filesystem containing ``path``."""
    import shutil

    path = Path(path)
    parent = path if path.is_dir() else path.parent
    parent.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(str(parent)).free
