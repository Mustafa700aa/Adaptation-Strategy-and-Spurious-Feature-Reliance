"""Tests for architectural test-set isolation and the release gate."""

from __future__ import annotations

import json

import pytest

from wb_adapt.storage.release_gate import FrozenTestEvaluation, ReleaseGate
from wb_adapt.storage.sealed_test import (
    AccessAudit,
    PreFreezeDataAccess,
    PreFreezeEvaluation,
    SealedTestAccessError,
    Split,
)


@pytest.fixture
def audit(tmp_path):
    return AccessAudit(tmp_path / "audit.jsonl")


def read_events(audit):
    lines = audit.path.read_text(encoding="utf-8").strip().splitlines()
    return [json.loads(line) for line in lines]


def test_train_access_reaches_stage2_placeholder(audit):
    access = PreFreezeDataAccess(audit)
    # Train is allowed, but Stage 2 loading is not implemented yet.
    with pytest.raises(NotImplementedError):
        access.load_split(Split.TRAIN, purpose="unit-test")


def test_test_data_access_denied_and_audited(audit):
    access = PreFreezeDataAccess(audit)
    with pytest.raises(SealedTestAccessError):
        access.load_split(Split.TEST, purpose="training")
    events = read_events(audit)
    denied = [e for e in events if e["event"] == "access_denied"]
    assert len(denied) == 1
    assert denied[0]["split"] == "test" and denied[0]["operation"] == "load_split"
    assert denied[0]["context"] == "training"


def test_integrity_only_hashing_permitted_for_test(audit, tmp_path):
    parquet = tmp_path / "test-00000-of-00001.parquet"
    parquet.write_bytes(b"raw-bytes-no-parsing")
    access = PreFreezeDataAccess(audit)
    digest = access.integrity_sha256(Split.TEST, parquet)
    import hashlib
    assert digest == hashlib.sha256(b"raw-bytes-no-parsing").hexdigest()
    events = read_events(audit)
    integrity = [e for e in events if e["event"] == "integrity_sha256"]
    assert len(integrity) == 1
    assert integrity[0]["parsed"] is False and integrity[0]["decoded"] is False


def test_pre_freeze_evaluation_blocks_test_features_and_predictions(audit):
    pre = PreFreezeEvaluation(audit)
    with pytest.raises(SealedTestAccessError):
        pre.request_features(Split.TEST)
    with pytest.raises(SealedTestAccessError):
        pre.request_predictions(Split.TEST)
    assert len([e for e in read_events(audit) if e["event"] == "access_denied"]) == 2
    # Validation is allowed by the guard (no exception from the guard itself).
    pre.request_features(Split.VALIDATION)
    pre.request_predictions(Split.VALIDATION)


def valid_record(tmp_path):
    record = {
        "schema_version": "1.0",
        "freeze_tag": "protocol-freeze-v1",
        "freeze_commit": "0" * 40,
        "clean_tree": True,
        "ledger_complete": True,
        "analysis_script_sha256": "2" * 64,
        "config_hash": "3" * 64,
        "workload_accounting": {"total_encoder_runs": 136,
                                "total_lp_fits": 38},
    }
    path = tmp_path / "protocol_freeze.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def test_release_gate_requires_record(tmp_path, audit):
    with pytest.raises(SealedTestAccessError):
        ReleaseGate.verify_and_issue(tmp_path / "missing.json", audit)


@pytest.mark.parametrize("patch", [
    {"clean_tree": False},
    {"ledger_complete": False},
])
def test_release_gate_rejects_incomplete_records(tmp_path, audit, patch):
    path = valid_record(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    record.update(patch)
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SealedTestAccessError):
        ReleaseGate.verify_and_issue(path, audit)


def test_release_gate_rejects_missing_fields(tmp_path, audit):
    path = valid_record(tmp_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    del record["analysis_script_sha256"]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(SealedTestAccessError):
        ReleaseGate.verify_and_issue(path, audit)


def test_frozen_evaluation_requires_real_capability(tmp_path, audit):
    with pytest.raises(SealedTestAccessError):
        FrozenTestEvaluation(capability=None, audit=audit)
    with pytest.raises(SealedTestAccessError):
        FrozenTestEvaluation(
            capability={"freeze_tag": "fake"}, audit=audit)


def test_frozen_evaluation_authorizes_only_after_gate(tmp_path, audit):
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    from wb_adapt.storage.atomic import sha256_file

    path = valid_record(tmp_path)
    capability = ReleaseGate.verify_and_issue(path, audit)
    frozen = FrozenTestEvaluation(capability, audit)

    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(buf, format="PNG")
    pq_path = tmp_path / "test-00000-of-00001.parquet"
    pq.write_table(pa.table({"image": [buf.getvalue()], "label": [1], "place": [0]}), pq_path)
    rows = frozen.load_test_split(pq_path, sha256_file(pq_path))
    assert len(rows) == 1 and rows[0]["group"] == "1,0"
    events = read_events(audit)
    authorized = [e for e in events if e["event"] == "authorized_test_access"]
    assert len(authorized) == 1
    assert authorized[0]["freeze_tag"] == "protocol-freeze-v1"
