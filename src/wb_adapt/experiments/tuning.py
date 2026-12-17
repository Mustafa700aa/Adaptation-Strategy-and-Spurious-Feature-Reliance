"""Stage 5: Learning-rate tuning at 100% level (seeds 4701, 4702) and freeze."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

from .. import constants
from ..config import AllConfigs, config_hash
from ..data.access import DataAccess
from ..identifiers import RunDefinition
from ..logging import log_event
from ..storage.artifacts import ArtifactStore, ArtifactVerificationError
from ..storage.atomic import atomic_write_json
from ..storage.execution_ledger import ExecutionLedger
from ..storage.ledger import STATUS_SUCCEEDED
from ..storage.sealed_test import AccessAudit
from ..training.engine import execute_encoder_run, execute_lp_run
from ..workload import materialize_all_runs


class TuningError(RuntimeError):
    """Raised when Stage 5 tuning prerequisites, execution, or freeze fail."""


def _artifact_root_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["artifact_root"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _ledger_path_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _load_or_create_ledger(repo_root: Path, cfg: AllConfigs) -> ExecutionLedger:
    path = _ledger_path_of(repo_root, cfg)
    if path.is_file():
        return ExecutionLedger.load(path)
    defs = materialize_all_runs(cfg.protocol)
    return ExecutionLedger.create(path, defs)


def best_tuning_score(history: list[dict[str, Any]]) -> tuple[float, int, dict[str, Any]]:
    """Return (best_score, best_epoch, entry) using (TDWA + WGA) / 2."""
    if not history:
        raise TuningError("empty epoch history in tuning run")
    scored = [
        (0.5 * (float(e["tdwa"]) + float(e["wga"])), int(e["epoch"]), e)
        for e in history
    ]
    # Earliest epoch wins ties by preserving first maximum.
    best_score, best_ep, best_entry = max(scored, key=lambda item: item[0])
    return float(best_score), best_ep, best_entry


def select_arm_learning_rate(
    arm: str, candidate_seed_scores: dict[float, dict[int, float]]
) -> dict[str, Any]:
    """Select one LR per arm by highest mean score; ties resolve to smaller LR."""
    if not candidate_seed_scores:
        raise TuningError(f"no candidate scores for arm {arm}")
    summaries: list[dict[str, Any]] = []
    for lr, seed_map in sorted(candidate_seed_scores.items()):
        if not seed_map:
            raise TuningError(f"missing seed scores for {arm} lr={lr}")
        mean_score = float(sum(seed_map.values()) / len(seed_map))
        summaries.append({
            "lr": float(lr),
            "seed_scores": {str(k): float(v) for k, v in sorted(seed_map.items())},
            "mean_score": mean_score,
        })
    best_mean = max(s["mean_score"] for s in summaries)
    # Tie-break strictly to the smaller learning rate.
    winner = min(
        (s for s in summaries if s["mean_score"] == best_mean),
        key=lambda s: s["lr"],
    )
    return {
        "arm": arm,
        "selected_lr": float(winner["lr"]),
        "best_mean_score": float(winner["mean_score"]),
        "candidates": summaries,
    }


def learning_rates_for_run(cfg: AllConfigs, arm: str, lr_candidate: float) -> dict[str, float]:
    """Build the learning_rates dict passed to execute_lp_run / execute_encoder_run."""
    if arm == "lp":
        return {"head": float(lr_candidate)}
    head_lr = float(cfg.learning_rates["candidates"][arm]["head"])
    key = "encoder" if arm == "full_ft" else "adapter"
    return {key: float(lr_candidate), "head": head_lr}


def ensure_frozen_features(
    repo_root: Path, cfg: AllConfigs
) -> tuple[Path, Path]:
    """Ensure frozen CLIP train/validation features exist locally (restoring from Drive if needed)."""
    work_root = Path(cfg.paths["work_root"])
    feat_dir = work_root / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))

    paths: dict[str, Path] = {}
    for split in ("train", "validation"):
        npz_path = feat_dir / f"frozen_clip_{split}.npz"
        meta_path = feat_dir / f"frozen_clip_{split}.meta.json"
        if not (npz_path.is_file() and meta_path.is_file()):
            try:
                src_npz, _ = store.read_committed(f"pilot_frozen_clip_{split}_features")
                src_meta, _ = store.read_committed(f"pilot_frozen_clip_{split}_meta")
            except ArtifactVerificationError as exc:
                raise TuningError(
                    f"frozen {split} features not found locally or in Drive ArtifactStore; "
                    f"run 'wb-adapt pilot' first ({exc})"
                ) from exc
            shutil.copy2(src_npz, npz_path)
            shutil.copy2(src_meta, meta_path)
        paths[split] = npz_path
    return paths["train"], paths["validation"]


def _load_per_epoch_history(
    repo_root: Path, cfg: AllConfigs, run_id: str
) -> list[dict[str, Any]]:
    work_root = Path(cfg.paths["work_root"])
    local_path = work_root / "runs" / run_id / "per_epoch_validation.json"
    if local_path.is_file():
        with local_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))
    try:
        committed_path, _ = store.read_committed(f"{run_id}__per_epoch")
    except ArtifactVerificationError as exc:
        raise TuningError(f"missing per_epoch_validation for completed run {run_id}: {exc}") from exc
    with committed_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _tuning_runs(protocol: dict[str, Any]) -> list[RunDefinition]:
    return [d for d in materialize_all_runs(protocol) if d.block == "tuning"]


def build_tuning_queue(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    arms: list[str] | None = None,
) -> dict[str, Any]:
    """Dry-run inspection of the 24 Stage 5 tuning runs."""
    root = Path(repo_root).resolve()
    ledger = _load_or_create_ledger(root, cfg)
    t_runs = _tuning_runs(cfg.protocol)
    if arms:
        allowed = set(arms)
        t_runs = [d for d in t_runs if d.arm in allowed]

    queue = []
    by_status: dict[str, int] = {}
    for d in t_runs:
        st = ledger.get(d.run_id).status
        by_status[st] = by_status.get(st, 0) + 1
        queue.append({
            "run_id": d.run_id,
            "arm": d.arm,
            "run_type": d.run_type,
            "tuning_seed": d.tuning_seed,
            "lr_candidate": d.lr_candidate,
            "status": st,
        })
    return {
        "stage": 5,
        "profile": cfg.profile,
        "total_tuning_runs": len(queue),
        "status_counts": by_status,
        "pending_runs": sum(1 for q in queue if q["status"] != STATUS_SUCCEEDED),
        "test_data_in_tuning": cfg.learning_rates["tuning"]["test_data_in_tuning"],
        "queue": queue,
    }


def freeze_tuning_learning_rates(
    repo_root: Path,
    cfg: AllConfigs,
    ledger: ExecutionLedger,
) -> dict[str, Any]:
    """Verify all 24 tuning runs succeeded, select one LR per arm, and freeze."""
    all_t = _tuning_runs(cfg.protocol)
    incomplete = [d.run_id for d in all_t if ledger.get(d.run_id).status != STATUS_SUCCEEDED]
    if incomplete:
        raise TuningError(
            f"cannot freeze learning rates: {len(incomplete)} tuning runs not succeeded"
        )

    per_arm_scores: dict[str, dict[float, dict[int, float]]] = {}
    per_run_records: dict[str, dict[str, Any]] = {}
    for d in all_t:
        history = _load_per_epoch_history(repo_root, cfg, d.run_id)
        score, best_ep, best_entry = best_tuning_score(history)
        lr = float(d.lr_candidate)
        seed = int(d.tuning_seed)
        per_arm_scores.setdefault(d.arm, {}).setdefault(lr, {})[seed] = score
        per_run_records[d.run_id] = {
            "arm": d.arm,
            "lr_candidate": lr,
            "tuning_seed": seed,
            "best_epoch": best_ep,
            "best_score": score,
            "tdwa": float(best_entry["tdwa"]),
            "wga": float(best_entry["wga"]),
        }

    selected: dict[str, dict[str, Any]] = {}
    frozen_lrs: dict[str, dict[str, float]] = {}
    for arm in cfg.protocol["arms"]:
        sel = select_arm_learning_rate(arm, per_arm_scores[arm])
        selected[arm] = sel
        frozen_lrs[arm] = learning_rates_for_run(cfg, arm, sel["selected_lr"])

    record = {
        "schema_version": "1.0",
        "kind": "frozen_learning_rates",
        "condition": "level_100_only",
        "scoring": cfg.learning_rates["tuning"]["best_epoch_score"],
        "tie_break": cfg.learning_rates["tuning"]["tie_break"],
        "config_sha256": config_hash(cfg.canonical_run_base()),
        "selected_per_arm": selected,
        "frozen_learning_rates": frozen_lrs,
        "runs": per_run_records,
    }

    work_root = Path(cfg.paths["work_root"])
    local_freeze = work_root / "tuning" / "frozen_learning_rates.json"
    atomic_write_json(local_freeze, record)
    ledger_freeze = _ledger_path_of(repo_root, cfg).parent / "frozen_learning_rates.json"
    atomic_write_json(ledger_freeze, record)

    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))
    marker = store.commit_payload(
        local_freeze,
        "frozen_learning_rates",
        artifact_type="frozen_learning_rates",
        run_id="stage5_tuning",
        config_sha256=record["config_sha256"],
    )
    record["artifact_commit_id"] = f"{marker['artifact_id']}.gen{marker['generation']:06d}"
    atomic_write_json(local_freeze, record)
    atomic_write_json(ledger_freeze, record)
    log_event("tuning_frozen", frozen_learning_rates=frozen_lrs)
    return record


def load_frozen_learning_rates(repo_root: str | Path, cfg: AllConfigs) -> dict[str, dict[str, float]]:
    """Load verified frozen learning rates produced by Stage 5."""
    root = Path(repo_root).resolve()
    ledger_freeze = _ledger_path_of(root, cfg).parent / "frozen_learning_rates.json"
    work_freeze = Path(cfg.paths["work_root"]) / "tuning" / "frozen_learning_rates.json"
    for candidate in (ledger_freeze, work_freeze):
        if candidate.is_file():
            with candidate.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return data["frozen_learning_rates"]
    store = ArtifactStore(Path(cfg.paths["work_root"]), _artifact_root_of(root, cfg))
    try:
        committed, _ = store.read_committed("frozen_learning_rates")
        with committed.open("r", encoding="utf-8") as fh:
            return json.load(fh)["frozen_learning_rates"]
    except ArtifactVerificationError as exc:
        raise TuningError(
            "frozen learning rates not found; complete Stage 5 ('wb-adapt tune') first"
        ) from exc


def run_tuning(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    arms: list[str] | None = None,
    limit: int | None = None,
    gradient_checkpointing: bool = False,
    run_lp_fn: Callable[..., dict[str, Any]] | None = None,
    run_encoder_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute pending Stage 5 tuning runs and freeze LRs once all 24 succeed."""
    root = Path(repo_root).resolve()
    ledger = _load_or_create_ledger(root, cfg)
    all_t = _tuning_runs(cfg.protocol)
    target_runs = [d for d in all_t if not arms or d.arm in set(arms)]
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

    completed_this_call: list[str] = []
    preloaded_caches: dict[str, dict[str, Any]] = {}
    encoder_runs_done = 0
    for defn in pending:
        lrs = learning_rates_for_run(cfg, defn.arm, float(defn.lr_candidate))
        log_event("tuning_run_start", run_id=defn.run_id, learning_rates=lrs)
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
        completed_this_call.append(defn.run_id)

    total_succeeded = sum(
        1 for d in all_t if ledger.get(d.run_id).status == STATUS_SUCCEEDED
    )
    frozen_record = None
    if total_succeeded == len(all_t):
        frozen_record = freeze_tuning_learning_rates(root, cfg, ledger)

    return {
        "stage": 5,
        "profile": cfg.profile,
        "executed_this_call": completed_this_call,
        "tuning_succeeded": total_succeeded,
        "tuning_total": len(all_t),
        "frozen": frozen_record is not None,
        "frozen_learning_rates": (
            frozen_record["frozen_learning_rates"] if frozen_record else None
        ),
    }
