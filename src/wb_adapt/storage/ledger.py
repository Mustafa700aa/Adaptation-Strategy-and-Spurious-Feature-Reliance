"""Ledger statuses, transitions, and run-state records.

Statuses: planned, queued, running, resumable, succeeded, failed.
Planned or queued runs are NEVER counted as completed. ``succeeded`` is
terminal and immutable, reachable only through verified evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

from ..identifiers import RunDefinition

LEDGER_SCHEMA_VERSION = "1.0"

STATUS_PLANNED = "planned"
STATUS_QUEUED = "queued"
STATUS_RUNNING = "running"
STATUS_RESUMABLE = "resumable"
STATUS_SUCCEEDED = "succeeded"
STATUS_FAILED = "failed"
ALL_STATUSES = (STATUS_PLANNED, STATUS_QUEUED, STATUS_RUNNING,
                STATUS_RESUMABLE, STATUS_SUCCEEDED, STATUS_FAILED)

VALID_TRANSITIONS: dict[str, set[str]] = {
    STATUS_PLANNED: {STATUS_QUEUED, STATUS_FAILED},
    STATUS_QUEUED: {STATUS_RUNNING, STATUS_PLANNED, STATUS_FAILED},
    STATUS_RUNNING: {STATUS_RESUMABLE, STATUS_SUCCEEDED, STATUS_FAILED},
    STATUS_RESUMABLE: {STATUS_QUEUED, STATUS_RUNNING, STATUS_FAILED},
    STATUS_FAILED: {STATUS_QUEUED},  # retry requires review; never silent
    STATUS_SUCCEEDED: set(),        # terminal and immutable
}


class LedgerError(Exception):
    """Base ledger error."""


class LedgerStateError(LedgerError):
    """Raised on an invalid state transition or success-evidence defect."""


@dataclass
class RunState:
    run_id: str
    block: str
    run_type: str
    arm: str
    level_pct: int
    replicate: Optional[int] = None
    tuning_seed: Optional[int] = None
    lr_candidate: Optional[float] = None
    loss: str = "erm"
    status: str = STATUS_PLANNED
    config_sha256: Optional[str] = None
    attempts: int = 0
    artifact_commit_ids: list[str] = field(default_factory=list)
    verified: bool = False
    last_error: Optional[str] = None
    verification: Optional[dict] = None

    @staticmethod
    def from_definition(defn: RunDefinition) -> "RunState":
        return RunState(
            run_id=defn.run_id, block=defn.block, run_type=defn.run_type,
            arm=defn.arm, level_pct=defn.level_pct, replicate=defn.replicate,
            tuning_seed=defn.tuning_seed, lr_candidate=defn.lr_candidate,
            loss=defn.loss,
        )

    def to_dict(self) -> dict:
        return asdict(self)


def check_transition(current: str, new: str) -> None:
    """Raise LedgerStateError if current -> new is not a valid transition."""
    if new not in ALL_STATUSES:
        raise LedgerStateError(f"unknown status: {new!r}")
    if new not in VALID_TRANSITIONS[current]:
        raise LedgerStateError(f"invalid transition {current} -> {new}")





def counts_of(states: dict[str, RunState]) -> dict[str, int]:
    """Status counts. Planned/queued runs are never counted as completed."""
    out = {s: 0 for s in ALL_STATUSES}
    for state in states.values():
        out[state.status] += 1
    out["total"] = len(states)
    out["completed_verified"] = out[STATUS_SUCCEEDED]
    return out


def accounting_of(states: dict[str, RunState]) -> dict[str, int]:
    """Expected-workload accounting by block and run type."""
    acc = {"core_encoder_runs": 0, "core_lp_fits": 0,
           "sensitivity_encoder_runs": 0, "sensitivity_lp_fits": 0,
           "tuning_encoder_runs": 0, "tuning_lp_fits": 0,
           "total_encoder_runs": 0, "total_lp_fits": 0}
    for s in states.values():
        suffix = "encoder_runs" if s.run_type == "encoder_training" else "lp_fits"
        acc[f"{s.block}_{suffix}"] += 1
    acc["total_encoder_runs"] = (acc["core_encoder_runs"]
                                 + acc["sensitivity_encoder_runs"]
                                 + acc["tuning_encoder_runs"])
    acc["total_lp_fits"] = (acc["core_lp_fits"] + acc["sensitivity_lp_fits"]
                            + acc["tuning_lp_fits"])
    return acc
