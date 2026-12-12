"""Tests for atomic writes and hashing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wb_adapt.storage.atomic import (
    AtomicWriteError,
    atomic_write_bytes,
    atomic_write_json,
    read_json_verified,
    sha256_bytes,
    sha256_file,
)


def test_sha256_known_vector():
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_sha256_file_matches_bytes(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"hello world")
    assert sha256_file(p) == sha256_bytes(b"hello world")


def test_atomic_write_roundtrip(tmp_path):
    target = tmp_path / "sub" / "data.json"
    payload = {"b": 2, "a": 1}
    digest = atomic_write_json(target, payload)
    assert digest == sha256_bytes(json.dumps(
        payload, sort_keys=True, separators=(",", ":")).encode())
    loaded, got_hash = read_json_verified(target, digest)
    assert loaded == payload and got_hash == digest


def test_atomic_write_overwrite_replaces(tmp_path):
    target = tmp_path / "x.txt"
    atomic_write_bytes(target, b"first")
    atomic_write_bytes(target, b"second")
    assert target.read_bytes() == b"second"
    # No leftover temporary files.
    leftovers = [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_read_json_verified_hash_mismatch(tmp_path):
    p = tmp_path / "y.json"
    atomic_write_json(p, {"k": 1})
    with pytest.raises(AtomicWriteError):
        read_json_verified(p, "0" * 64)


def test_write_failure_leaves_no_partial_target(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("i am a file, not a directory")
    with pytest.raises(Exception):
        atomic_write_bytes(blocker / "inner" / "x.bin", b"data")
    assert blocker.read_text() == "i am a file, not a directory"
