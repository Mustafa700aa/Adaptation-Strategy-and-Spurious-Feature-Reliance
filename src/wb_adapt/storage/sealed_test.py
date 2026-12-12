"""Architectural test-set isolation (enforced below the CLI).

Before protocol freeze, only ``PreFreezeDataAccess`` and
``PreFreezeEvaluation`` objects exist, and they can only reach the train
and validation splits. The only permitted pre-freeze operation touching
the test parquet is integrity-only SHA-256 streaming: no parsing, no
label exposure, no image decoding. Every denied access is recorded in an
append-only JSONL audit log. Test evaluation requires the capability
issued by ``wb_adapt.storage.release_gate.ReleaseGate``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .atomic import sha256_file


class Split(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class SealedTestAccessError(PermissionError):
    """Raised on any unauthorized attempt to reach sealed test data."""


@dataclass(frozen=True)
class TestAccessCapability:
    freeze_tag: str
    freeze_commit: str
    release_record_sha256: str

    def describe(self) -> dict:
        return {
            "freeze_tag": self.freeze_tag,
            "freeze_commit": self.freeze_commit,
            "release_record_sha256": self.release_record_sha256,
        }


class AccessAudit:
    """Append-only JSONL audit log of data-access decisions."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _append(self, event: dict) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, sort_keys=True, default=str) + "\n")

    def record_denied(self, *, split: str, operation: str, context: str,
                      reason: str) -> None:
        self._append({
            "event": "access_denied", "split": split, "operation": operation,
            "context": context, "reason": reason,
        })

    def record_integrity_hash(self, *, split: str, path: str, sha256: str) -> None:
        self._append({
            "event": "integrity_sha256", "split": split, "path": path,
            "sha256": sha256, "parsed": False, "decoded": False,
        })

    def record_authorized_test_access(self, *, operation: str,
                                      capability: TestAccessCapability) -> None:
        self._append({
            "event": "authorized_test_access", "operation": operation,
            **capability.describe(),
        })


class PreFreezeDataAccess:
    """Pre-freeze data access: train/validation only; test is sealed."""

    ALLOWED = frozenset({Split.TRAIN, Split.VALIDATION})

    def __init__(self, audit: AccessAudit, loader=None):
        self.audit = audit
        self._loader = loader

    def attach_loader(self, loader) -> None:
        # Stage 3: attach a loader for ALLOWED splits only; the test-split
        # guard above still runs before any loader call.
        self._loader = loader

    def load_split(self, split: Split | str, *, purpose: str) -> Any:
        split = Split(split)
        if split is Split.TEST:
            self.audit.record_denied(
                split=split.value, operation="load_split",
                context=purpose, reason="test set sealed before protocol freeze",
            )
            raise SealedTestAccessError(
                f"test data access denied before protocol freeze (context={purpose!r})"
            )
        if split not in self.ALLOWED:
            raise ValueError(f"unknown split: {split!r}")
        if self._loader is None:
            raise NotImplementedError("no data loader attached")
        return self._loader(split)

    def integrity_sha256(self, split: Split | str, parquet_path: str | Path) -> str:
        """Integrity-only SHA-256 streaming; never parses or decodes content."""
        split = Split(split)
        digest = sha256_file(parquet_path)
        self.audit.record_integrity_hash(
            split=split.value, path=str(parquet_path), sha256=digest
        )
        return digest


class PreFreezeEvaluation:
    """Pre-freeze evaluation guard: no test features or predictions."""

    def __init__(self, audit: AccessAudit):
        self.audit = audit

    def _check(self, split: Split | str, operation: str) -> None:
        if Split(split) is Split.TEST:
            self.audit.record_denied(
                split=Split.TEST.value, operation=operation,
                context="pre_freeze_evaluation",
                reason="test features/predictions forbidden before freeze",
            )
            raise SealedTestAccessError(
                f"{operation} on test data denied before protocol freeze"
            )

    def request_features(self, split: Split | str) -> None:
        self._check(split, "extract_features")

    def request_predictions(self, split: Split | str) -> None:
        self._check(split, "save_predictions")
