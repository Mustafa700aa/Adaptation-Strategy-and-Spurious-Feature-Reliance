"""The execution ledger: single bookkeeping authority for the workload.

Atomic persistence with a rolling backup; every save is read back and
verified. ``mark_success`` is the only path to ``succeeded`` and requires
full verification evidence.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from ..identifiers import RunDefinition
from .atomic import atomic_write_json
from .ledger import (
    LEDGER_SCHEMA_VERSION, STATUS_RUNNING, STATUS_SUCCEEDED,
    LedgerError, LedgerStateError, RunState, accounting_of, check_transition,
    counts_of,
)


class ExecutionLedger:

    def __init__(self, path: str | Path, states: dict[str, RunState]):
        self.path = Path(path)
        self._states = states

    @classmethod
    def create(cls, path: str | Path, defs: list[RunDefinition]) -> "ExecutionLedger":
        states: dict[str, RunState] = {}
        for defn in defs:
            if defn.run_id in states:
                raise LedgerError(f"duplicate run_id: {defn.run_id}")
            states[defn.run_id] = RunState.from_definition(defn)
        ledger = cls(path, states)
        ledger.save()
        return ledger

    @classmethod
    def load(cls, path: str | Path) -> "ExecutionLedger":
        path = Path(path)
        backup = path.with_suffix(path.suffix + ".bak")
        data, errors = None, []
        for candidate in (path, backup):
            if not candidate.is_file():
                errors.append(f"missing: {candidate}")
                continue
            try:
                with candidate.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                break
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"corrupt: {candidate}: {exc}")
        if data is None:
            raise LedgerError(f"cannot load ledger: {errors}")
        if data.get("schema_version") != LEDGER_SCHEMA_VERSION:
            raise LedgerError("ledger schema version mismatch")
        states = {}
        for run_id, payload in data["runs"].items():
            if payload.get("run_id") != run_id:
                raise LedgerError(f"ledger run_id mismatch for {run_id}")
            states[run_id] = RunState(**payload)
        return cls(path, states)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": LEDGER_SCHEMA_VERSION,
                   "runs": {rid: s.to_dict() for rid, s in self._states.items()}}
        # Main file first (atomic), then back up the freshly written file:
        # the backup therefore holds the last *successful* save and is only
        # consulted when the main file is unreadable.
        atomic_write_json(self.path, payload)
        shutil.copy2(self.path, self.path.with_suffix(self.path.suffix + ".bak"))
        with self.path.open("r", encoding="utf-8") as fh:
            check = json.load(fh)
        if len(check.get("runs", {})) != len(self._states):
            raise LedgerError("ledger read-back verification failed")

    def get(self, run_id: str) -> RunState:
        try:
            return self._states[run_id]
        except KeyError:
            raise LedgerError(f"unknown run_id: {run_id}") from None

    def run_ids(self) -> list[str]:
        return sorted(self._states)

    def transition(self, run_id: str, new_status: str, *,
                   reason: str = "", config_sha256: str | None = None) -> RunState:
        state = self.get(run_id)
        check_transition(state.status, new_status)
        state.status = new_status
        if config_sha256 is not None:
            state.config_sha256 = config_sha256
        if new_status == STATUS_RUNNING:
            state.attempts += 1
        if new_status == "failed":
            state.last_error = reason or "unspecified failure"
        self.save()
        return state

    def mark_success(self, run_id: str, *, evidence: dict[str, Any]) -> RunState:
        """Promote a running run to succeeded only with verified evidence."""
        state = self.get(run_id)
        if state.status != STATUS_RUNNING:
            raise LedgerStateError(
                f"mark_success requires status running, got {state.status}")
        expectations = {"result_schema_valid": True,
                        "required_artifacts_verified": True,
                        "commit_marker_ids": list,
                        "quality_gates_passed": True}
        for key, want in expectations.items():
            if key not in evidence:
                raise LedgerStateError(f"success evidence missing {key!r}")
            if callable(want):
                if not isinstance(evidence[key], want):
                    raise LedgerStateError(f"success evidence {key!r} wrong type")
            elif evidence[key] is not want:
                raise LedgerStateError(
                    f"success evidence {key!r} must be {want!r}, got {evidence[key]!r}")
        state.status = STATUS_SUCCEEDED
        state.verified = True
        state.verification = evidence
        state.artifact_commit_ids = list(evidence["commit_marker_ids"])
        state.last_error = None
        self.save()
        return state

    def counts(self) -> dict[str, int]:
        return counts_of(self._states)

    def accounting(self) -> dict[str, int]:
        return accounting_of(self._states)
