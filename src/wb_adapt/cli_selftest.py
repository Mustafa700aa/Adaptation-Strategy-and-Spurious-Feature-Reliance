"""CLI storage self-test: fault-injected checks of the persistence layer."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path


def cmd_storage_selftest(args) -> int:
    from .storage.artifacts import (ArtifactStore, ArtifactVerificationError,
                                    InsufficientStorageError)
    from .storage.atomic import atomic_write_json, sha256_file
    from .storage.sealed_test import (AccessAudit, PreFreezeDataAccess,
                                      PreFreezeEvaluation,
                                      SealedTestAccessError, Split)

    results: dict = {}
    with tempfile.TemporaryDirectory(prefix="wb_adapt_selftest_") as tmp:
        tmp_path = Path(tmp)
        work, persistent = tmp_path / "work", tmp_path / "drive"
        work.mkdir()
        store = ArtifactStore(work, persistent)
        local = work / "payload.bin"
        local.write_bytes(b"self-test payload" * 1000)
        marker = store.commit_payload(
            local, "selftest-artifact", artifact_type="test",
            run_id="selftest", config_sha256="0" * 64)
        payload, m = store.read_committed("selftest-artifact")
        results["commit_roundtrip"] = (
            m["sha256"] == marker["sha256"] == sha256_file(payload))

        def bad_transfer(src, dst):
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(Path(src).read_bytes()[:10])

        store2 = ArtifactStore(tmp_path / "w2", tmp_path / "d2",
                               transfer=bad_transfer)
        local2 = tmp_path / "w2" / "p.bin"
        local2.parent.mkdir(parents=True, exist_ok=True)
        local2.write_bytes(b"x" * 500)
        try:
            store2.commit_payload(local2, "bad", artifact_type="test")
            results["corrupt_transfer_rejected"] = False
        except ArtifactVerificationError:
            results["corrupt_transfer_rejected"] = True

        store3 = ArtifactStore(tmp_path / "w3", tmp_path / "d3",
                               free_space_of=lambda p: 10)
        try:
            store3.commit_payload(local, "tight", artifact_type="test")
            results["insufficient_storage_rejected"] = False
        except InsufficientStorageError:
            results["insufficient_storage_rejected"] = True

        audit = AccessAudit(tmp_path / "audit.jsonl")
        access = PreFreezeDataAccess(audit)
        try:
            access.load_split(Split.TEST, purpose="selftest")
            results["test_access_denied"] = False
        except SealedTestAccessError:
            results["test_access_denied"] = True
        pre_eval = PreFreezeEvaluation(audit)
        try:
            pre_eval.request_features(Split.TEST)
            results["test_features_denied"] = False
        except SealedTestAccessError:
            results["test_features_denied"] = True
        results["audit_events_recorded"] = (
            (tmp_path / "audit.jsonl").read_text().count("\n") >= 2
        )
        atomic_write_json(tmp_path / "atomic.json", {"ok": True})
        results["atomic_write"] = (tmp_path / "atomic.json").is_file()
    ok = all(bool(v) for v in results.values())
    print(json.dumps({"storage_selftest": results, "pass": ok}, indent=2))
    return 0 if ok else 1
