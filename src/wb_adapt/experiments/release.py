"""Stage 9 protocol freeze: verifies all 174 runs + diagnostics and creates release record."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from .. import constants
from ..config import AllConfigs, config_hash
from ..schemas import validate_release_record
from ..storage.artifacts import ArtifactStore, ArtifactVerificationError
from ..storage.atomic import atomic_write_json, sha256_file
from ..storage.execution_ledger import ExecutionLedger
from ..storage.ledger import STATUS_SUCCEEDED
from ..workload import materialize_all_runs


class ReleaseError(RuntimeError):
    """Raised when Stage 9 protocol-freeze prerequisites fail."""


def _ledger_path_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _artifact_root_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["artifact_root"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def compute_analysis_script_sha256(repo_root: Path) -> str:
    """Deterministic SHA-256 over analysis code and YAML contrast/bootstrap specs."""
    files: list[Path] = []
    analysis_pkg = repo_root / "src" / "wb_adapt" / "analysis"
    if analysis_pkg.is_dir():
        files.extend(sorted(analysis_pkg.rglob("*.py")))
    analysis_cfg = repo_root / "analysis"
    if analysis_cfg.is_dir():
        files.extend(sorted(analysis_cfg.glob("*.yaml")))
    if not files:
        raise ReleaseError("no analysis files found to hash")
    h = hashlib.sha256()
    for p in files:
        rel = p.relative_to(repo_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(sha256_file(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _git_info(repo_root: Path) -> tuple[str, bool]:
    res_head = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    if res_head.returncode != 0 or not res_head.stdout.strip():
        raise ReleaseError("cannot determine git HEAD commit")
    res_status = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True, text=True, check=False,
    )
    if res_status.returncode != 0:
        raise ReleaseError("cannot inspect git status")
    dirty = bool(res_status.stdout.strip())
    return res_head.stdout.strip(), not dirty


def _verify_all_diagnostics_complete(repo_root: Path, cfg: AllConfigs) -> None:
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))
    if not (work_root / "diagnostics" / "lp_frozen_reference.json").is_file():
        try:
            store.read_committed("lp_frozen_reference")
        except ArtifactVerificationError as exc:
            raise ReleaseError(
                "missing Stage 7 lp_frozen_reference diagnostics"
            ) from exc

    diag_runs = [
        d for d in materialize_all_runs(cfg.protocol)
        if d.block in ("core", "sensitivity") and d.run_type == "encoder_training"
    ]
    missing: list[str] = []
    for d in diag_runs:
        if (work_root / "diagnostics" / f"{d.run_id}__diagnostics.json").is_file():
            continue
        try:
            store.read_committed(f"{d.run_id}__diagnostics")
        except ArtifactVerificationError:
            missing.append(d.run_id)
    if missing:
        raise ReleaseError(
            f"missing Stage 7 diagnostics for {len(missing)} runs (e.g. {missing[0]})"
        )


def create_protocol_freeze(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    freeze_tag: str = "protocol-freeze-v1",
) -> dict[str, Any]:
    """Verify full workload completion and write ``release/protocol_freeze.json``."""
    root = Path(repo_root).resolve()
    commit, clean_tree = _git_info(root)
    if not clean_tree:
        raise ReleaseError(
            "source tree is dirty; commit or clean all changes before protocol freeze"
        )

    ledger_path = _ledger_path_of(root, cfg)
    if not ledger_path.is_file():
        raise ReleaseError(f"missing execution ledger at {ledger_path}")
    ledger = ExecutionLedger.load(ledger_path)
    counts = ledger.counts()
    accounting = ledger.accounting()
    incomplete = [
        rid for rid in ledger.run_ids()
        if ledger.get(rid).status != STATUS_SUCCEEDED or not ledger.get(rid).verified
    ]
    if incomplete or counts["completed_verified"] != 174:
        raise ReleaseError(
            f"ledger incomplete: {counts['completed_verified']}/174 verified runs"
        )
    if (
        accounting["total_encoder_runs"] != constants.WORKLOAD_ACCOUNTING["total_encoder_runs"]
        or accounting["total_lp_fits"] != constants.WORKLOAD_ACCOUNTING["total_lp_fits"]
    ):
        raise ReleaseError(f"unexpected ledger accounting: {accounting}")

    _verify_all_diagnostics_complete(root, cfg)

    record = {
        "schema_version": "1.0",
        "freeze_tag": str(freeze_tag),
        "freeze_commit": commit,
        "clean_tree": True,
        "ledger_complete": True,
        "analysis_script_sha256": compute_analysis_script_sha256(root),
        "config_hash": config_hash(cfg.canonical_run_base()),
        "workload_accounting": {
            "total_encoder_runs": int(accounting["total_encoder_runs"]),
            "total_lp_fits": int(accounting["total_lp_fits"]),
        },
    }
    validate_release_record(record)

    release_path = root / "release" / "protocol_freeze.json"
    atomic_write_json(release_path, record)

    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(root, cfg))
    marker = store.commit_payload(
        release_path,
        "protocol_freeze",
        artifact_type="release_record",
        run_id="stage9_release",
        config_sha256=record["config_hash"],
    )
    return {
        "release_record_path": str(release_path),
        "artifact_commit_id": f"{marker['artifact_id']}.gen{marker['generation']:06d}",
        "record": record,
    }
