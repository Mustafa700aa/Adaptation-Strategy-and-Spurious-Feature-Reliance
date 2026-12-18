"""Release gate: the sole issuer of test-access capabilities.

A ``TestAccessCapability`` is created only from a valid protocol-freeze
record (release/protocol_freeze.json) whose ledger is complete and whose
source tree was clean at the freeze commit. ``FrozenTestEvaluation`` is
the only interface permitted to load test data, and it requires this
capability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from ..schemas import validate_release_record
from .atomic import sha256_file
from .sealed_test import (
    AccessAudit,
    SealedTestAccessError,
    TestAccessCapability,
)


class ReleaseGate:
    """Issues test-access capabilities only from a valid freeze record."""

    REQUIRED_FIELDS = {
        "schema_version", "freeze_tag", "freeze_commit", "clean_tree",
        "ledger_complete", "analysis_script_sha256", "config_hash",
        "workload_accounting",
    }

    @classmethod
    def verify_and_issue(
        cls, release_record_path: str | Path,
        audit: AccessAudit | None = None,
    ) -> TestAccessCapability:
        path = Path(release_record_path)
        if not path.is_file():
            raise SealedTestAccessError(
                f"no protocol-freeze record at {path}; test set remains sealed"
            )
        record_sha = sha256_file(path)
        try:
            with path.open("r", encoding="utf-8") as fh:
                record = json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise SealedTestAccessError(
                f"unreadable protocol-freeze record: {exc}"
            ) from exc
        if not isinstance(record, dict):
            raise SealedTestAccessError("freeze record must be a JSON object")
        missing = cls.REQUIRED_FIELDS - set(record)
        if missing:
            raise SealedTestAccessError(
                f"freeze record missing fields: {sorted(missing)}"
            )
        if record.get("clean_tree") is not True:
            raise SealedTestAccessError("freeze record requires clean_tree=true")
        if record.get("ledger_complete") is not True:
            raise SealedTestAccessError(
                "freeze record requires ledger_complete=true "
                "(136 encoder runs and 38 LP fits verified)"
            )
        try:
            validate_release_record(record)
        except jsonschema.ValidationError as exc:
            raise SealedTestAccessError(
                f"invalid protocol-freeze record schema: {exc.message}"
            ) from exc
        return TestAccessCapability(
            freeze_tag=str(record["freeze_tag"]),
            freeze_commit=str(record["freeze_commit"]),
            release_record_sha256=record_sha,
        )


class FrozenTestEvaluation:
    """Post-freeze evaluation: requires a verified release capability."""

    def __init__(self, capability: TestAccessCapability, audit: AccessAudit):
        if not isinstance(capability, TestAccessCapability):
            raise SealedTestAccessError(
                "FrozenTestEvaluation requires a TestAccessCapability issued "
                "by ReleaseGate.verify_and_issue"
            )
        self.capability = capability
        self.audit = audit

    def load_test_split(
        self,
        parquet_path: str | Path,
        expected_sha256: str,
    ) -> list[dict[str, Any]]:
        """Verify SHA-256, audit authorized access, and load the test split."""
        from ..data import dataset

        path = Path(parquet_path)
        dataset.verify_parquet_sha256(path, expected_sha256)
        self.audit.record_authorized_test_access(
            operation="load_test_split", capability=self.capability
        )
        return dataset.load_rows(path, "test")
