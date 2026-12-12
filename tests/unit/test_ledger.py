"""Tests for the execution ledger: statuses, transitions, persistence."""

from __future__ import annotations

import json

import pytest

from wb_adapt import constants
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.storage.ledger import (
    STATUS_FAILED,
    STATUS_PLANNED,
    STATUS_QUEUED,
    STATUS_RESUMABLE,
    STATUS_RUNNING,
    STATUS_SUCCEEDED,
    LedgerStateError,
    check_transition,
)

GOOD_EVIDENCE = {
    "result_schema_valid": True,
    "required_artifacts_verified": True,
    "commit_marker_ids": ["ckpt_rule_b", "metrics"],
    "quality_gates_passed": True,
}


@pytest.fixture
def ledger(all_runs, tmp_path):
    return ExecutionLedger.create(tmp_path / "ledger.json", all_runs)


def test_create_all_planned_never_completed(ledger):
    counts = ledger.counts()
    assert counts[STATUS_PLANNED] == 174
    assert counts["completed_verified"] == 0
    assert counts["total"] == 174


def test_planned_not_counted_as_completed_after_queue(ledger, all_runs):
    first = all_runs[0].run_id
    ledger.transition(first, STATUS_QUEUED)
    counts = ledger.counts()
    assert counts[STATUS_QUEUED] == 1
    assert counts["completed_verified"] == 0


def test_valid_transition_chain_to_success(ledger, all_runs):
    rid = all_runs[0].run_id
    ledger.transition(rid, STATUS_QUEUED)
    state = ledger.transition(rid, STATUS_RUNNING, config_sha256="a" * 64)
    assert state.attempts == 1
    state = ledger.mark_success(rid, evidence=GOOD_EVIDENCE)
    assert state.status == STATUS_SUCCEEDED and state.verified is True


def test_succeeded_is_terminal(ledger, all_runs):
    rid = all_runs[0].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.transition(rid, STATUS_RUNNING)
    ledger.mark_success(rid, evidence=GOOD_EVIDENCE)
    with pytest.raises(LedgerStateError):
        ledger.transition(rid, STATUS_QUEUED)
    with pytest.raises(LedgerStateError):
        ledger.transition(rid, STATUS_FAILED)


def test_success_requires_running(ledger, all_runs):
    rid = all_runs[0].run_id
    ledger.transition(rid, STATUS_QUEUED)
    with pytest.raises(LedgerStateError):
        ledger.mark_success(rid, evidence=GOOD_EVIDENCE)


@pytest.mark.parametrize("missing", list(GOOD_EVIDENCE))
def test_success_requires_all_evidence(ledger, all_runs, missing):
    rid = all_runs[0].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.transition(rid, STATUS_RUNNING)
    evidence = {k: v for k, v in GOOD_EVIDENCE.items() if k != missing}
    with pytest.raises(LedgerStateError):
        ledger.mark_success(rid, evidence=evidence)


@pytest.mark.parametrize("field", ["result_schema_valid",
                                  "required_artifacts_verified",
                                  "quality_gates_passed"])
def test_success_rejects_false_evidence(ledger, all_runs, field):
    rid = all_runs[0].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.transition(rid, STATUS_RUNNING)
    evidence = dict(GOOD_EVIDENCE)
    evidence[field] = False
    with pytest.raises(LedgerStateError):
        ledger.mark_success(rid, evidence=evidence)


def test_interrupt_resume_flow(ledger, all_runs):
    rid = all_runs[5].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.transition(rid, STATUS_RUNNING)
    ledger.transition(rid, STATUS_RESUMABLE, reason="session reset")
    ledger.transition(rid, STATUS_QUEUED)
    state = ledger.transition(rid, STATUS_RUNNING)
    assert state.attempts == 2
    ledger.mark_success(rid, evidence=GOOD_EVIDENCE)


def test_failed_retry_requires_explicit_queue(ledger, all_runs):
    rid = all_runs[7].run_id
    ledger.transition(rid, STATUS_FAILED, reason="config mismatch")
    with pytest.raises(LedgerStateError):
        ledger.transition(rid, STATUS_RUNNING)
    ledger.transition(rid, STATUS_QUEUED)  # reviewed retry
    ledger.transition(rid, STATUS_RUNNING)


def test_save_load_roundtrip(ledger, all_runs):
    rid = all_runs[3].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.transition(rid, STATUS_RUNNING)
    reloaded = ExecutionLedger.load(ledger.path)
    assert reloaded.get(rid).status == STATUS_RUNNING
    assert reloaded.get(rid).attempts == 1
    assert reloaded.accounting() == constants.WORKLOAD_ACCOUNTING


def test_corrupt_main_falls_back_to_backup(ledger, all_runs):
    rid = all_runs[2].run_id
    ledger.transition(rid, STATUS_QUEUED)
    ledger.path.write_text("{corrupt json", encoding="utf-8")
    reloaded = ExecutionLedger.load(ledger.path)
    assert reloaded.get(rid).status == STATUS_QUEUED


def test_unknown_transition_rejected():
    with pytest.raises(LedgerStateError):
        check_transition(STATUS_SUCCEEDED, STATUS_RUNNING)
    with pytest.raises(LedgerStateError):
        check_transition(STATUS_PLANNED, "nonexistent")
