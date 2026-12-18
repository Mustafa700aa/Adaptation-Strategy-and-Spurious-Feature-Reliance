"""Stage 7: DFR (Rule A & B), s-DFR (Rule B), and exploratory representation drift."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import constants
from ..config import AllConfigs, config_hash
from ..data.access import DataAccess
from ..data.preprocessing import CLIP_MEAN, CLIP_STD, preprocessing_hash
from ..diagnostics.dfr import DFRClassifier, SDFRClassifier
from ..diagnostics.drift import compute_representation_drift, serialize_dfr_head
from ..features.cache import load_features, save_features
from ..identifiers import RunDefinition
from ..logging import log_event
from ..storage.artifacts import ArtifactStore, ArtifactVerificationError
from ..storage.atomic import atomic_write_json
from ..storage.execution_ledger import ExecutionLedger
from ..storage.ledger import STATUS_SUCCEEDED
from ..storage.sealed_test import AccessAudit, PreFreezeEvaluation, Split
from ..training.models import build_arm_model, load_trainable_state_dict
from ..training.subset_loader import (
    load_or_build_uint8_cache,
    load_validation_halves,
    select_indices_by_ids,
)
from ..workload import materialize_all_runs
from .tuning import ensure_frozen_features


class DiagnosticsError(RuntimeError):
    """Raised when Stage 7 diagnostics fail prerequisites or quality gates."""


def _artifact_root_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["artifact_root"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _ledger_path_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _diag_runs(
    protocol: dict[str, Any],
    *,
    blocks: list[str] | None = None,
    arms: list[str] | None = None,
) -> list[RunDefinition]:
    target_blocks = set(blocks or ["core", "sensitivity"])
    runs = [
        d for d in materialize_all_runs(protocol)
        if d.block in target_blocks and d.run_type == "encoder_training"
    ]
    if arms:
        allowed = set(arms)
        runs = [d for d in runs if d.arm in allowed]
    return runs


def _diag_done(store: ArtifactStore, work_root: Path, run_id: str) -> bool:
    local = work_root / "diagnostics" / f"{run_id}__diagnostics.json"
    if local.is_file():
        return True
    try:
        store.read_committed(f"{run_id}__diagnostics")
        return True
    except ArtifactVerificationError:
        return False


def _load_manifest_for_run(
    store: ArtifactStore, work_root: Path, run_id: str
) -> dict[str, Any]:
    local = work_root / "runs" / run_id / "manifest.json"
    if local.is_file():
        with local.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    p, _ = store.read_committed(f"{run_id}__manifest")
    with p.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def resolve_checkpoint_path(
    store: ArtifactStore, work_root: Path, run_id: str, ckpt_str: str
) -> Path:
    """Resolve a checkpoint locally or restore from Drive ArtifactStore."""
    p = Path(ckpt_str)
    if p.is_file():
        return p
    aid = f"{run_id}__{p.stem}"
    committed, _ = store.read_committed(aid)
    return committed


def extract_embeddings_from_checkpoint(
    *,
    arm: str,
    seed: int,
    ckpt_path: Path,
    images_u8: np.ndarray,
    base_clip_model: Any | None = None,
    device: str = "cpu",
    batch_size: int = 64,
    local_files_only: bool = False,
) -> np.ndarray:
    """Load an adapted checkpoint and extract 512-D L2-normalized embeddings."""
    import torch
    import torch.nn.functional as F

    model, _ = build_arm_model(
        arm,
        head_seed=seed,
        base_clip_model=base_clip_model,
        local_files_only=local_files_only,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)
    load_trainable_state_dict(model, sd)
    model = model.to(device)
    model.eval()

    mean_t = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    use_amp = device.startswith("cuda")
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(images_u8), batch_size):
            t = torch.from_numpy(np.ascontiguousarray(images_u8[i : i + batch_size])).to(
                device=device
            )
            xb = t.permute(0, 3, 1, 2).to(dtype=torch.float32).div_(255.0)
            xb = xb.sub_(mean_t).div_(std_t)
            with torch.amp.autocast("cuda", enabled=use_amp):
                emb = model.clip_model.get_image_features(pixel_values=xb)
                if hasattr(emb, "pooler_output"):
                    emb = emb.pooler_output
                emb = F.normalize(emb.float(), dim=-1)
            chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def fit_lp_frozen_reference(
    repo_root: Path, cfg: AllConfigs
) -> dict[str, Any]:
    """Fit DFR and s-DFR once on frozen CLIP dfr_half embeddings (LP reference)."""
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))
    ref_path = work_root / "diagnostics" / "lp_frozen_reference.json"
    if ref_path.is_file():
        with ref_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    try:
        committed, _ = store.read_committed("lp_frozen_reference")
        with committed.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        atomic_write_json(ref_path, data)
        return data
    except ArtifactVerificationError:
        pass

    _, val_feat_path = ensure_frozen_features(repo_root, cfg)
    val_payload, _ = load_features(val_feat_path)
    _, dfr_ids = load_validation_halves(repo_root)
    dfr_idx = select_indices_by_ids(val_payload["ids"], dfr_ids)

    dfr_rows = [
        {
            "id": val_payload["ids"][i],
            "group": val_payload["groups"][i],
            "y": int(val_payload["y"][i]),
            "a": int(val_payload["a"][i]),
        }
        for i in dfr_idx
    ]
    dfr_feats = np.asarray(val_payload["features"][dfr_idx], dtype=np.float32)

    dfr_clf = DFRClassifier(target="class").fit(dfr_rows, dfr_feats)
    sdfr_clf = SDFRClassifier().fit(dfr_rows, dfr_feats)

    ref = {
        "schema_version": "1.0",
        "kind": "lp_frozen_reference_diagnostics",
        "arm": "lp",
        "note": (
            "Encoder is frozen and dfr_half is fixed; reported once as a "
            "frozen-feature reference (Phase 3 Section 7.1 & 11.3)."
        ),
        "dfr_half_count": len(dfr_rows),
        "dfr_head": serialize_dfr_head(dfr_clf),
        "sdfr_head": serialize_dfr_head(sdfr_clf),
        "representation_drift": {
            "exploratory": True,
            "metric": "mean_cosine_distance_1_minus_cos_sim",
            "overall": 0.0,
            "per_group": {g: 0.0 for g in ("0,0", "0,1", "1,0", "1,1")},
            "count": len(dfr_rows),
        },
    }
    atomic_write_json(ref_path, ref)
    m = store.commit_payload(
        ref_path, "lp_frozen_reference", artifact_type="diagnostics",
        run_id="stage7_lp_reference", config_sha256=config_hash(cfg.canonical_run_base()),
    )
    ref["artifact_commit_id"] = f"{m['artifact_id']}.gen{m['generation']:06d}"
    atomic_write_json(ref_path, ref)
    return ref


def build_diagnostics_queue(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    blocks: list[str] | None = None,
    arms: list[str] | None = None,
) -> dict[str, Any]:
    """Inspect pending Stage 7 diagnostics across succeeded encoder runs."""
    root = Path(repo_root).resolve()
    ledger_path = _ledger_path_of(root, cfg)
    if not ledger_path.is_file():
        raise DiagnosticsError(f"no execution ledger at {ledger_path}")
    ledger = ExecutionLedger.load(ledger_path)
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(root, cfg))

    runs = _diag_runs(cfg.protocol, blocks=blocks, arms=arms)
    queue = []
    ready_pending = 0
    blocked_not_succeeded = 0
    completed = 0
    for d in runs:
        st = ledger.get(d.run_id).status
        done = _diag_done(store, work_root, d.run_id)
        if done:
            completed += 1
        elif st == STATUS_SUCCEEDED:
            ready_pending += 1
        else:
            blocked_not_succeeded += 1
        queue.append({
            "run_id": d.run_id,
            "block": d.block,
            "arm": d.arm,
            "level_pct": d.level_pct,
            "replicate": d.replicate,
            "run_status": st,
            "diagnostics_done": done,
        })

    return {
        "stage": 7,
        "profile": cfg.profile,
        "total_encoder_runs_targeted": len(queue),
        "diagnostics_completed": completed,
        "ready_pending": ready_pending,
        "blocked_not_succeeded": blocked_not_succeeded,
        "lp_reference_done": (work_root / "diagnostics" / "lp_frozen_reference.json").is_file(),
        "test_access_permitted": False,
        "queue": queue,
    }


def run_diagnostics(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    blocks: list[str] | None = None,
    arms: list[str] | None = None,
    limit: int | None = None,
    extract_ckpt_fn: Callable[..., np.ndarray] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Run Stage 7 DFR (Rule A & B), s-DFR (Rule B), and drift on dfr_half."""
    root = Path(repo_root).resolve()
    ledger = ExecutionLedger.load(_ledger_path_of(root, cfg))
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(root, cfg))
    audit = AccessAudit(work_root / "access_audit.jsonl")
    pre_eval = PreFreezeEvaluation(audit)
    pre_eval.request_features(Split.VALIDATION)

    lp_ref = fit_lp_frozen_reference(root, cfg)

    _, val_feat_path = ensure_frozen_features(root, cfg)
    val_payload, _ = load_features(val_feat_path)
    _, dfr_ids = load_validation_halves(root)
    dfr_idx = select_indices_by_ids(val_payload["ids"], dfr_ids)
    frozen_dfr_feats = np.asarray(val_payload["features"][dfr_idx], dtype=np.float32)
    dfr_rows = [
        {
            "id": val_payload["ids"][i],
            "group": val_payload["groups"][i],
            "y": int(val_payload["y"][i]),
            "a": int(val_payload["a"][i]),
        }
        for i in dfr_idx
    ]
    dfr_groups = [r["group"] for r in dfr_rows]
    dfr_ys = [r["y"] for r in dfr_rows]
    dfr_as = [r["a"] for r in dfr_rows]

    target_runs = _diag_runs(cfg.protocol, blocks=blocks, arms=arms)
    pending = [
        d for d in target_runs
        if ledger.get(d.run_id).status == STATUS_SUCCEEDED
        and not _diag_done(store, work_root, d.run_id)
    ]
    if limit is not None:
        pending = pending[: max(0, int(limit))]

    dfr_u8 = None
    if pending and extract_ckpt_fn is None:
        expected_path = root / "data_manifest" / "expected_dataset.json"
        with expected_path.open("r", encoding="utf-8") as fh:
            expected = json.load(fh)
        data_access = DataAccess(cfg, expected, audit)
        val_cache, _ = load_or_build_uint8_cache(
            data_access, pre_eval, Split.VALIDATION.value,
            work_root / "image_cache" / "validation_uint8.npz",
            int(cfg.dataset["split_totals"]["validation"]),
        )
        u8_idx = select_indices_by_ids(val_cache["ids"], dfr_ids)
        dfr_u8 = val_cache["images"][u8_idx]

    if device is None:
        try:
            import torch
            active_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            active_device = "cpu"
    else:
        active_device = device

    extractor = extract_ckpt_fn or extract_embeddings_from_checkpoint
    completed_this_call: list[str] = []
    p_hash = preprocessing_hash()

    for idx_run, defn in enumerate(pending):
        t0 = time.time()
        manifest = _load_manifest_for_run(store, work_root, defn.run_id)
        sel = manifest["selection"]
        shared = bool(sel.get("shared_checkpoint"))
        rule_a_ep = int(sel["rule_a_epoch"])
        rule_b_ep = int(sel["rule_b_epoch"])
        seed = int(defn.training_seed or defn.tuning_seed)

        ckpt_b_path = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_b_checkpoint"])
        feats_b = extractor(
            arm=defn.arm, seed=seed, ckpt_path=ckpt_b_path,
            images_u8=dfr_u8, device=active_device,
            local_files_only=(idx_run > 0 and extract_ckpt_fn is None),
        )
        if feats_b.shape != (len(dfr_rows), int(cfg.model["feature_dim"])) or not np.isfinite(feats_b).all():
            raise DiagnosticsError(f"invalid Rule-B dfr_half features for {defn.run_id}")

        feat_b_path = work_root / "features" / "dfr_half" / f"{defn.run_id}__rule_b_ep{rule_b_ep:02d}.npz"
        save_features(
            feat_b_path, dfr_ids, dfr_groups, dfr_ys, dfr_as, feats_b,
            {
                "run_id": defn.run_id, "rule": "B", "epoch": rule_b_ep,
                "model_revision": cfg.model["revision"], "preprocessing_hash": p_hash,
            },
        )
        dfr_b = DFRClassifier(target="class").fit(dfr_rows, feats_b)
        sdfr_b = SDFRClassifier().fit(dfr_rows, feats_b)
        drift_b = compute_representation_drift(frozen_dfr_feats, feats_b, dfr_groups)

        if shared:
            dfr_a_head = serialize_dfr_head(dfr_b)
            drift_a = drift_b
        else:
            ckpt_a_path = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_a_checkpoint"])
            feats_a = extractor(
                arm=defn.arm, seed=seed, ckpt_path=ckpt_a_path,
                images_u8=dfr_u8, device=active_device,
                local_files_only=(extract_ckpt_fn is None),
            )
            if feats_a.shape != (len(dfr_rows), int(cfg.model["feature_dim"])) or not np.isfinite(feats_a).all():
                raise DiagnosticsError(f"invalid Rule-A dfr_half features for {defn.run_id}")
            feat_a_path = work_root / "features" / "dfr_half" / f"{defn.run_id}__rule_a_ep{rule_a_ep:02d}.npz"
            save_features(
                feat_a_path, dfr_ids, dfr_groups, dfr_ys, dfr_as, feats_a,
                {
                    "run_id": defn.run_id, "rule": "A", "epoch": rule_a_ep,
                    "model_revision": cfg.model["revision"], "preprocessing_hash": p_hash,
                },
            )
            dfr_a = DFRClassifier(target="class").fit(dfr_rows, feats_a)
            dfr_a_head = serialize_dfr_head(dfr_a)
            drift_a = compute_representation_drift(frozen_dfr_feats, feats_a, dfr_groups)

        diag_record = {
            "schema_version": "1.0",
            "run_id": defn.run_id,
            "block": defn.block,
            "arm": defn.arm,
            "level_pct": defn.level_pct,
            "replicate": defn.replicate,
            "loss": defn.loss,
            "shared_checkpoint": shared,
            "rule_a_epoch": rule_a_ep,
            "rule_b_epoch": rule_b_ep,
            "dfr_half_count": len(dfr_rows),
            "dfr_rule_a": dfr_a_head,
            "dfr_rule_b": serialize_dfr_head(dfr_b),
            "sdfr_rule_b": serialize_dfr_head(sdfr_b),
            "drift_rule_b": drift_b,
            "drift_rule_a": drift_a,
            "elapsed_seconds": float(time.time() - t0),
        }
        diag_path = work_root / "diagnostics" / f"{defn.run_id}__diagnostics.json"
        atomic_write_json(diag_path, diag_record)
        m = store.commit_payload(
            diag_path, f"{defn.run_id}__diagnostics", artifact_type="diagnostics",
            run_id=defn.run_id, config_sha256=manifest.get("config_sha256"),
        )
        log_event(
            "diagnostics_complete",
            run_id=defn.run_id,
            dfr_c_b=dfr_b.selected_c,
            drift_overall=drift_b["overall"],
            commit=f"{m['artifact_id']}.gen{m['generation']:06d}",
        )
        completed_this_call.append(defn.run_id)

    total_done = sum(1 for d in target_runs if _diag_done(store, work_root, d.run_id))
    return {
        "stage": 7,
        "profile": cfg.profile,
        "lp_frozen_reference_c": lp_ref["dfr_head"]["selected_c"],
        "executed_this_call": completed_this_call,
        "diagnostics_completed": total_done,
        "diagnostics_total": len(target_runs),
        "complete": total_done == len(target_runs),
    }
