"""Stage 6 (core grid) and Stage 8 (class-weighted sensitivity grid) runners."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from ..config import AllConfigs
from ..data.access import DataAccess
from ..identifiers import RunDefinition
from ..logging import log_event
from ..storage.execution_ledger import ExecutionLedger
from ..storage.ledger import STATUS_SUCCEEDED
from ..storage.sealed_test import AccessAudit
from ..training.engine import execute_encoder_run, execute_lp_run
from ..workload import materialize_all_runs
from .tuning import ensure_frozen_features, load_frozen_learning_rates


class GridExecutionError(RuntimeError):
    """Raised when Stage 6/8 prerequisites or execution fail."""


def _ledger_path_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _load_or_create_ledger(repo_root: Path, cfg: AllConfigs) -> ExecutionLedger:
    path = _ledger_path_of(repo_root, cfg)
    if path.is_file():
        return ExecutionLedger.load(path)
    return ExecutionLedger.create(path, materialize_all_runs(cfg.protocol))


def _ordered_grid_runs(
    protocol: dict[str, Any],
    *,
    block: str,
    levels: list[int] | None = None,
    arms: list[str] | None = None,
    replicates: list[int] | None = None,
) -> list[RunDefinition]:
    """Return runs for ``block`` in protocol order (endpoints 100 & 5 first)."""
    all_defs = [d for d in materialize_all_runs(protocol) if d.block == block]
    if block == "core":
        # Phase 3 Section 10.2: endpoints 100% and 5% before 25% and 10%.
        level_priority = {100: 0, 5: 1, 25: 2, 10: 3}
    else:
        level_priority = {100: 0, 5: 1}
    arm_priority = {a: idx for idx, a in enumerate(protocol["arms"])}

    filtered = all_defs
    if levels:
        lvl_set = {int(x) for x in levels}
        filtered = [d for d in filtered if d.level_pct in lvl_set]
    if arms:
        arm_set = set(arms)
        filtered = [d for d in filtered if d.arm in arm_set]
    if replicates:
        rep_set = {int(x) for x in replicates}
        filtered = [d for d in filtered if d.replicate in rep_set]

    return sorted(
        filtered,
        key=lambda d: (
            level_priority.get(d.level_pct, 99),
            arm_priority.get(d.arm, 99),
            int(d.replicate or 0),
        ),
    )


def build_grid_queue(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    block: str,
    levels: list[int] | None = None,
    arms: list[str] | None = None,
    replicates: list[int] | None = None,
) -> dict[str, Any]:
    """Inspect the core (Stage 6) or sensitivity (Stage 8) execution queue."""
    if block not in ("core", "sensitivity"):
        raise GridExecutionError(f"unsupported grid block: {block!r}")
    root = Path(repo_root).resolve()
    ledger = _load_or_create_ledger(root, cfg)
    runs = _ordered_grid_runs(
        cfg.protocol, block=block, levels=levels, arms=arms, replicates=replicates
    )

    frozen_lrs = None
    try:
        frozen_lrs = load_frozen_learning_rates(root, cfg)
    except Exception:
        frozen_lrs = None

    queue = []
    by_status: dict[str, int] = {}
    for d in runs:
        st = ledger.get(d.run_id).status
        by_status[st] = by_status.get(st, 0) + 1
        queue.append({
            "run_id": d.run_id,
            "arm": d.arm,
            "run_type": d.run_type,
            "level_pct": d.level_pct,
            "replicate": d.replicate,
            "loss": d.loss,
            "status": st,
        })

    return {
        "stage": 6 if block == "core" else 8,
        "block": block,
        "profile": cfg.profile,
        "total_runs": len(queue),
        "status_counts": by_status,
        "pending_runs": sum(1 for q in queue if q["status"] != STATUS_SUCCEEDED),
        "frozen_learning_rates_ready": frozen_lrs is not None,
        "test_access_permitted": False,
        "queue": queue,
    }


def run_grid(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    block: str,
    levels: list[int] | None = None,
    arms: list[str] | None = None,
    replicates: list[int] | None = None,
    limit: int | None = None,
    gradient_checkpointing: bool = False,
    run_lp_fn: Callable[..., dict[str, Any]] | None = None,
    run_encoder_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute pending runs for ``core`` (Stage 6) or ``sensitivity`` (Stage 8)."""
    if block not in ("core", "sensitivity"):
        raise GridExecutionError(f"unsupported grid block: {block!r}")
    root = Path(repo_root).resolve()
    try:
        frozen_lrs = load_frozen_learning_rates(root, cfg)
    except Exception as exc:
        raise GridExecutionError(
            f"cannot run {block} before Stage 5 learning rates are frozen: {exc}"
        ) from exc

    ledger = _load_or_create_ledger(root, cfg)
    all_block_runs = _ordered_grid_runs(cfg.protocol, block=block)
    target_runs = _ordered_grid_runs(
        cfg.protocol, block=block, levels=levels, arms=arms, replicates=replicates
    )
    pending = [d for d in target_runs if ledger.get(d.run_id).status != STATUS_SUCCEEDED]
    if limit is not None:
        pending = pending[: max(0, int(limit))]

    lp_runner = run_lp_fn or execute_lp_run
    enc_runner = run_encoder_fn or execute_encoder_run

    need_lp = any(d.run_type == "lp_fit" for d in pending)
    need_enc = any(d.run_type == "encoder_training" for d in pending)
    train_feat = val_feat = None
    if need_lp:
        train_feat, val_feat = ensure_frozen_features(root, cfg)

    data_access = None
    if need_enc:
        expected_path = root / "data_manifest" / "expected_dataset.json"
        with expected_path.open("r", encoding="utf-8") as fh:
            expected = json.load(fh)
        audit = AccessAudit(Path(cfg.paths["work_root"]) / "access_audit.jsonl")
        data_access = DataAccess(cfg, expected, audit)

    executed: list[str] = []
    preloaded_caches: dict[str, dict[str, Any]] = {}
    encoder_runs_done = 0

    for defn in pending:
        lrs = {k: float(v) for k, v in frozen_lrs[defn.arm].items()}
        log_event(f"{block}_run_start", run_id=defn.run_id, learning_rates=lrs)
        if defn.run_type == "lp_fit":
            lp_runner(
                repo_root=root,
                cfg=cfg,
                defn=defn,
                learning_rate=lrs["head"],
                train_features_path=train_feat,
                val_features_path=val_feat,
                ledger=ledger,
                provisional_lr=False,
            )
        else:
            kwargs: dict[str, Any] = {
                "repo_root": root,
                "cfg": cfg,
                "defn": defn,
                "learning_rates": lrs,
                "data_access": data_access,
                "ledger": ledger,
                "gradient_checkpointing": gradient_checkpointing,
            }
            if run_encoder_fn is None:
                kwargs["preloaded_caches"] = preloaded_caches
                kwargs["local_files_only"] = encoder_runs_done > 0
            enc_runner(**kwargs)
            encoder_runs_done += 1
        executed.append(defn.run_id)

    total_succeeded = sum(
        1 for d in all_block_runs if ledger.get(d.run_id).status == STATUS_SUCCEEDED
    )
    return {
        "stage": 6 if block == "core" else 8,
        "block": block,
        "profile": cfg.profile,
        "executed_this_call": executed,
        "block_succeeded": total_succeeded,
        "block_total": len(all_block_runs),
        "complete": total_succeeded == len(all_block_runs),
    }
