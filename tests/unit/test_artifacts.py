"""Tests for the staging / commit-marker persistence protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wb_adapt.storage.artifacts import (
    ArtifactStore,
    ArtifactVerificationError,
    InsufficientStorageError,
)
from wb_adapt.storage.markers import MarkerValidationError, list_generations, marker_path


def make_store(tmp_path, name, **kwargs):
    work = tmp_path / f"{name}_work"
    persistent = tmp_path / f"{name}_drive"
    work.mkdir()
    store = ArtifactStore(work, persistent, **kwargs)
    payload = work / "payload.bin"
    payload.write_bytes(b"checkpoint-bytes" * 100)
    return store, payload


def test_commit_and_read_roundtrip(tmp_path):
    store, payload = make_store(tmp_path, "a")
    marker = store.commit_payload(
        payload, "ckpt", artifact_type="checkpoint",
        run_id="core__lora_16__level_005__replicate_1__erm",
        config_sha256="1" * 64, epoch=7)
    assert marker["generation"] == 1 and marker["payload_verified"] is True
    got_path, got_marker = store.read_committed("ckpt")
    assert got_marker["sha256"] == marker["sha256"]
    assert got_path.read_bytes() == payload.read_bytes()


def test_recommit_identical_content_is_idempotent(tmp_path):
    store, payload = make_store(tmp_path, "b")
    m1 = store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    m2 = store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    assert m1["generation"] == m2["generation"] == 1
    assert len(list_generations(store.marker_root, "ckpt")) == 1


def test_changed_content_creates_new_immutable_generation(tmp_path):
    store, payload = make_store(tmp_path, "c")
    m1 = store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    payload.write_bytes(b"updated-bytes" * 100)
    m2 = store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    assert m2["generation"] == 2 and m1["generation"] == 1
    # Generation 1 remains readable and unchanged (immutable history).
    _, g1 = store.read_committed("ckpt", generation=1)
    _, g2 = store.read_committed("ckpt", generation=2)
    assert g1["sha256"] != g2["sha256"]
    assert g1["sha256"] == m1["sha256"]


def test_corrupted_transfer_rejected_and_unreadable(tmp_path):
    from pathlib import Path

    def bad_transfer(src, dst):
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(src).read_bytes()[:10])

    work = tmp_path / "w"
    work.mkdir()
    store = ArtifactStore(work, tmp_path / "d", transfer=bad_transfer)
    payload = work / "p.bin"
    payload.write_bytes(b"x" * 2048)
    with pytest.raises(ArtifactVerificationError):
        store.commit_payload(payload, "bad", artifact_type="test")
    with pytest.raises(ArtifactVerificationError):
        store.read_committed("bad")


def test_tampered_payload_after_commit_detected(tmp_path):
    store, payload = make_store(tmp_path, "d")
    store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    _, m = store.read_committed("ckpt")
    Path(m["final_path"]).write_bytes(b"tampered")
    with pytest.raises(ArtifactVerificationError):
        store.read_committed("ckpt")


def test_partial_marker_rejected(tmp_path):
    store, payload = make_store(tmp_path, "e")
    store.commit_payload(payload, "ckpt", artifact_type="checkpoint")
    mp = marker_path(store.marker_root, "ckpt", 1)
    mp.write_text("{partial", encoding="utf-8")
    with pytest.raises(MarkerValidationError):
        store.read_committed("ckpt")


def test_missing_marker_rejected(tmp_path):
    store, payload = make_store(tmp_path, "f")
    with pytest.raises(ArtifactVerificationError):
        store.read_committed("nonexistent")


def test_insufficient_storage_stops_before_transfer(tmp_path):
    calls = []

    def tracking_transfer(src, dst):
        calls.append(dst)

    store, payload = make_store(
        tmp_path, "g", transfer=tracking_transfer,
        free_space_of=lambda p: 100)  # payload is 1700 bytes + 64MiB margin
    with pytest.raises(InsufficientStorageError):
        store.commit_payload(payload, "tight", artifact_type="checkpoint")
    assert calls == []  # no transfer attempted
