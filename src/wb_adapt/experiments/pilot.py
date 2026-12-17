"""Stage 3: Frozen-CLIP pilot, DFR/s-DFR diagnostics, and ceiling-risk check.

Runs strictly on train and validation splits behind PreFreezeDataAccess and
PreFreezeEvaluation; the test split is never parsed, decoded, or embedded.
"""

from __future__ import annotations

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import __version__, constants
from ..config import AllConfigs, config_hash
from ..data.access import DataAccess
from ..data.preprocessing import preprocessing_hash
from ..diagnostics.dfr import DFRClassifier, SDFRClassifier
from ..features.cache import load_features
from ..features.extraction import (
    extract_split_features,
    preprocessing_equivalence_check,
)
from ..logging import log_event
from ..metrics.classification import classification_report
from ..models.clip import extract_embeddings, load_pinned_clip
from ..storage.artifacts import ArtifactStore
from ..storage.atomic import atomic_write_json
from ..storage.sealed_test import AccessAudit, PreFreezeEvaluation, Split
from ..training.linear_probe import EPOCHS, PILOT_LR, fit_linear_probe

CEILING_RISK_THRESHOLD = 0.90
EQUIV_TOLERANCE = 1e-4
EQUIV_SAMPLE_SIZE = 16


class PilotError(Exception):
    """Raised when the Stage 3 frozen-CLIP pilot fails a preflight or gate."""


class PilotQualityGateError(PilotError):
    """Raised when a Stage 3 quality gate (partition, features, equiv) fails."""


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise PilotError(f"required manifest not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _git_state(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return res.stdout.strip() if res.returncode == 0 else None
        except OSError:
            return None

    commit = _run(["rev-parse", "HEAD"])
    dirty = _run(["status", "--porcelain"])
    return {
        "git_commit": commit,
        "git_dirty": bool(dirty) if dirty is not None else None,
        "package_version": __version__,
    }


def _runtime_environment() -> tuple[dict[str, Any], str]:
    info: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": None,
        "cuda": None,
        "gpu": None,
    }
    device = "cpu"
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            device = "cuda"
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info, device


def _peak_gpu_memory_mb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    except ImportError:
        pass
    return None


def _verify_validation_partition(
    val_split: dict[str, Any], expected: dict[str, Any]
) -> tuple[list[str], list[str]]:
    sel_ids = [str(x) for x in val_split.get("selection_half_ids", [])]
    dfr_ids = [str(x) for x in val_split.get("dfr_half_ids", [])]
    if not sel_ids or not dfr_ids:
        raise PilotQualityGateError("validation_split.json missing half IDs")
    if len(set(sel_ids)) != len(sel_ids) or len(set(dfr_ids)) != len(dfr_ids):
        raise PilotQualityGateError("duplicate image IDs inside validation halves")
    if set(sel_ids) & set(dfr_ids):
        raise PilotQualityGateError("selection_half and dfr_half overlap")
    want_sel = int(expected["validation_partition"]["selection_half"]["total"])
    want_dfr = int(expected["validation_partition"]["dfr_half"]["total"])
    if len(sel_ids) != want_sel or len(dfr_ids) != want_dfr:
        raise PilotQualityGateError(
            f"validation half sizes {(len(sel_ids), len(dfr_ids))} "
            f"!= expected {(want_sel, want_dfr)}"
        )
    return sel_ids, dfr_ids


def _verify_features(
    payload: dict[str, Any],
    metadata: dict[str, Any],
    expected_count: int,
    feature_dim: int,
    split: str,
) -> None:
    feats = np.asarray(payload["features"])
    if feats.ndim != 2 or feats.shape != (expected_count, feature_dim):
        raise PilotQualityGateError(
            f"{split} features shape {feats.shape} != {(expected_count, feature_dim)}"
        )
    if not np.isfinite(feats).all():
        raise PilotQualityGateError(f"{split} cached features contain non-finite values")
    norms = np.linalg.norm(feats, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise PilotQualityGateError(
            f"{split} features are not L2-normalized (min={norms.min():.4f}, max={norms.max():.4f})"
        )
    if metadata.get("preprocessing_hash") != preprocessing_hash():
        raise PilotQualityGateError(f"{split} cache preprocessing_hash mismatch")
    if metadata.get("model_revision") != constants.MODEL_LOCKED["revision"]:
        raise PilotQualityGateError(f"{split} cache model_revision mismatch")


def _select_rule_epoch(history: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    if not history:
        raise PilotQualityGateError("empty training history; cannot select epoch")
    # Python's max() returns the first element achieving the maximum, matching
    # the earliest-epoch tie-breaking rule in Phase 3 Section 6.3.
    return max(history, key=lambda entry: entry[metric])


def _partition_validation(
    payload: dict[str, Any], sel_ids: list[str], dfr_ids: list[str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    id_to_idx = {str(img_id): idx for idx, img_id in enumerate(payload["ids"])}
    if len(id_to_idx) != len(payload["ids"]):
        raise PilotQualityGateError("duplicate image IDs in validation feature payload")

    def _subset(target_ids: list[str], label: str) -> dict[str, Any]:
        missing = [i for i in target_ids if i not in id_to_idx]
        if missing:
            raise PilotQualityGateError(
                f"{label} missing {len(missing)} IDs from validation features"
            )
        indices = [id_to_idx[i] for i in target_ids]
        rows = [
            {
                "id": payload["ids"][i],
                "group": payload["groups"][i],
                "y": int(payload["y"][i]),
                "a": int(payload["a"][i]),
            }
            for i in indices
        ]
        return {
            "ids": [r["id"] for r in rows],
            "groups": [r["group"] for r in rows],
            "y": np.array([r["y"] for r in rows], dtype=int),
            "a": np.array([r["a"] for r in rows], dtype=int),
            "rows": rows,
            "features": np.asarray(payload["features"][indices], dtype=np.float32),
        }

    return _subset(sel_ids, "selection_half"), _subset(dfr_ids, "dfr_half")


def _load_or_extract_split(
    *,
    split: str,
    data_access: DataAccess,
    pre_eval: PreFreezeEvaluation,
    model: Any,
    extract_fn: Callable[..., np.ndarray],
    device: str,
    cache_path: Path,
    expected_count: int,
    feature_dim: int,
    batch_size: int,
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    pre_eval.request_features(split)
    meta_path = cache_path.with_name(cache_path.stem + ".meta.json")
    if cache_path.is_file() and meta_path.is_file():
        payload, meta = load_features(cache_path)
        _verify_features(payload, meta, expected_count, feature_dim, split)
        return payload, meta, True

    result = extract_split_features(
        data_access=data_access,
        pre_eval=pre_eval,
        model=model,
        extract_fn=extract_fn,
        split=split,
        device=device,
        out_path=cache_path,
        batch_size=batch_size,
    )
    meta = result["metadata"]
    _verify_features(result, meta, expected_count, feature_dim, split)
    return result, meta, False


def _evaluate_ceiling_rule(dfr_wga: float) -> dict[str, Any]:
    triggered = bool(dfr_wga >= CEILING_RISK_THRESHOLD)
    action = (
        "downgrade H1a, five H1b arm contrasts, and H2b to descriptive "
        "interpretation before test unsealing; retain all runs"
        if triggered
        else "no ceiling downgrade; retain confirmatory interpretation plan"
    )
    return {
        "threshold": CEILING_RISK_THRESHOLD,
        "observed_dfr_wga": float(dfr_wga),
        "triggered": triggered,
        "protocol_action": action,
    }


def build_pilot_plan(repo_root: str | Path, cfg: AllConfigs) -> dict[str, Any]:
    """Build a dry-run Stage 3 pilot plan without loading PyTorch or CLIP."""
    root = Path(repo_root).resolve()
    manifest_dir = root / "data_manifest"
    expected = _load_json(manifest_dir / "expected_dataset.json")
    val_split = _load_json(manifest_dir / "validation_split.json")
    sel_ids, dfr_ids = _verify_validation_partition(val_split, expected)
    cache_root = Path(cfg.paths["dataset_cache"])
    parquets = {
        split: str(cache_root / "raw" / f"{split}-00000-of-00001.parquet")
        for split in ("train", "validation")
    }
    env_info, device = _runtime_environment()
    return {
        "stage": 3,
        "profile": cfg.profile,
        "model_id": cfg.model["model_id"],
        "model_revision": cfg.model["revision"],
        "feature_dim": cfg.model["feature_dim"],
        "preprocessing_hash": preprocessing_hash(),
        "validation_partition": {
            "selection_half": len(sel_ids),
            "dfr_half": len(dfr_ids),
        },
        "lp_baseline": {"lr": PILOT_LR, "epochs": EPOCHS, "seed": 2701},
        "dfr": cfg.protocol["dfr"],
        "ceiling_risk_threshold": CEILING_RISK_THRESHOLD,
        "test_access_permitted": False,
        "parquets_present": {s: Path(p).is_file() for s, p in parquets.items()},
        "environment": env_info,
        "device": device,
        "work_root": str(cfg.paths["work_root"]),
        "artifact_root": str(cfg.paths["artifact_root"]),
    }


def run_pilot(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    load_model_fn: Callable[[str, str], tuple[Any, Any]] | None = None,
    extract_fn: Callable[..., np.ndarray] | None = None,
    skip_equiv_check: bool = False,
    batch_size: int = 64,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute the Stage 3 frozen-CLIP validation-only pilot and persist report."""
    t_start = time.time()
    root = Path(repo_root).resolve()
    manifest_dir = root / "data_manifest"
    expected = _load_json(manifest_dir / "expected_dataset.json")
    val_split = _load_json(manifest_dir / "validation_split.json")
    sel_ids, dfr_ids = _verify_validation_partition(val_split, expected)

    work_root = Path(cfg.paths["work_root"])
    artifact_root = Path(cfg.paths["artifact_root"])
    if not artifact_root.is_absolute():
        artifact_root = root / artifact_root
    work_root.mkdir(parents=True, exist_ok=True)

    audit = AccessAudit(work_root / "access_audit.jsonl")
    data_access = DataAccess(cfg, expected, audit)
    pre_eval = PreFreezeEvaluation(audit)

    env_info, auto_device = _runtime_environment()
    active_device = device or auto_device
    loader = load_model_fn or load_pinned_clip
    extractor = extract_fn or extract_embeddings

    log_event("pilot_start", profile=cfg.profile, device=active_device)
    model, processor = loader(
        cfg.model["model_id"], cfg.model["revision"]
    )
    if hasattr(model, "to") and callable(model.to):
        model = model.to(active_device)

    equiv_max_diff: float | None = None
    if not skip_equiv_check:
        if processor is None:
            raise PilotQualityGateError(
                "CLIPProcessor required for preprocessing equivalence check"
            )
        sample_rows = data_access.load_rows(
            Split.VALIDATION, purpose="pilot_preprocessing_equivalence"
        )[:EQUIV_SAMPLE_SIZE]
        equiv_max_diff = preprocessing_equivalence_check(
            processor, [r["image_bytes"] for r in sample_rows]
        )
        if equiv_max_diff >= EQUIV_TOLERANCE:
            raise PilotQualityGateError(
                f"preprocessing equivalence check failed: max_diff={equiv_max_diff:.6g} >= {EQUIV_TOLERANCE}"
            )

    feature_dim = int(cfg.model["feature_dim"])
    feat_dir = work_root / "features"
    train_payload, train_meta, train_cached = _load_or_extract_split(
        split=Split.TRAIN.value,
        data_access=data_access,
        pre_eval=pre_eval,
        model=model,
        extract_fn=extractor,
        device=active_device,
        cache_path=feat_dir / "frozen_clip_train.npz",
        expected_count=int(expected["groups"]["train"]["total"]),
        feature_dim=feature_dim,
        batch_size=batch_size,
    )
    val_payload, val_meta, val_cached = _load_or_extract_split(
        split=Split.VALIDATION.value,
        data_access=data_access,
        pre_eval=pre_eval,
        model=model,
        extract_fn=extractor,
        device=active_device,
        cache_path=feat_dir / "frozen_clip_validation.npz",
        expected_count=int(expected["groups"]["validation"]["total"]),
        feature_dim=feature_dim,
        batch_size=batch_size,
    )

    sel_data, dfr_data = _partition_validation(val_payload, sel_ids, dfr_ids)

    t_lp = time.time()
    lp_seed = int(cfg.protocol["training_seeds"][0])
    lp_res = fit_linear_probe(
        train_payload["features"],
        train_payload["y"],
        sel_data["features"],
        sel_data["y"],
        sel_data["groups"],
        lr=PILOT_LR,
        seed=lp_seed,
        epochs=EPOCHS,
    )
    lp_seconds = float(time.time() - t_lp)
    rule_a = _select_rule_epoch(lp_res["history"], "tdwa")
    rule_b = _select_rule_epoch(lp_res["history"], "wga")

    t_dfr = time.time()
    dfr_clf = DFRClassifier(target="class").fit(dfr_data["rows"], dfr_data["features"])
    dfr_pred_sel = dfr_clf.predict(sel_data["features"])
    dfr_metrics = classification_report(sel_data["y"], dfr_pred_sel, sel_data["groups"])
    dfr_seconds = float(time.time() - t_dfr)

    t_sdfr = time.time()
    sdfr_clf = SDFRClassifier().fit(dfr_data["rows"], dfr_data["features"])
    sdfr_pred_sel = sdfr_clf.predict(sel_data["features"])
    sdfr_metrics = classification_report(sel_data["a"], sdfr_pred_sel, sel_data["groups"])
    sdfr_seconds = float(time.time() - t_sdfr)

    ceiling = _evaluate_ceiling_rule(dfr_metrics["wga"])
    recovery_gap = float(dfr_metrics["wga"] - rule_b["wga"])
    cfg_sha = config_hash(cfg.canonical_run_base())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "stage": 3,
        "kind": "frozen_clip_pilot_report",
        "profile": cfg.profile,
        "config_sha256": cfg_sha,
        "code": _git_state(root),
        "environment": env_info,
        "device": active_device,
        "peak_memory_mb": _peak_gpu_memory_mb(),
        "test_access": {"permitted": False, "test_parsed": False},
        "preprocessing_equivalence": {
            "checked": not skip_equiv_check,
            "max_abs_diff": equiv_max_diff,
            "tolerance": EQUIV_TOLERANCE,
            "preprocessing_hash": preprocessing_hash(),
        },
        "features": {
            "train": {**train_meta, "reused_cache": train_cached},
            "validation": {**val_meta, "reused_cache": val_cached},
        },
        "validation_partition": {
            "selection_half_count": len(sel_ids),
            "dfr_half_count": len(dfr_ids),
        },
        "linear_probe": {
            "lr": PILOT_LR,
            "provisional_lr": True,
            "seed": lp_seed,
            "epochs": EPOCHS,
            "rule_a_epoch": int(rule_a["epoch"]),
            "rule_a_metrics": rule_a,
            "rule_b_epoch": int(rule_b["epoch"]),
            "rule_b_metrics": rule_b,
            "history": lp_res["history"],
        },
        "dfr": {
            "fit_report": dfr_clf.report(),
            "selection_half_metrics": dfr_metrics,
            "recovery_gap_vs_lp_rule_b": recovery_gap,
        },
        "s_dfr": {
            "fit_report": sdfr_clf.report(),
            "selection_half_metrics": sdfr_metrics,
        },
        "ceiling_risk": ceiling,
        "timing_seconds": {
            "train_extract": train_meta.get("extract_seconds"),
            "validation_extract": val_meta.get("extract_seconds"),
            "lp": lp_seconds,
            "dfr": dfr_seconds,
            "s_dfr": sdfr_seconds,
            "total": float(time.time() - t_start),
        },
    }

    store = ArtifactStore(work_root, artifact_root)
    commit_ids = []
    for aid, path, atype in (
        ("pilot_frozen_clip_train_features", feat_dir / "frozen_clip_train.npz", "features"),
        ("pilot_frozen_clip_train_meta", feat_dir / "frozen_clip_train.meta.json", "metadata"),
        ("pilot_frozen_clip_validation_features", feat_dir / "frozen_clip_validation.npz", "features"),
        ("pilot_frozen_clip_validation_meta", feat_dir / "frozen_clip_validation.meta.json", "metadata"),
    ):
        marker = store.commit_payload(
            path, aid, artifact_type=atype, run_id="stage3_pilot", config_sha256=cfg_sha
        )
        commit_ids.append(f"{marker['artifact_id']}.gen{marker['generation']:06d}")

    report["feature_commit_ids"] = commit_ids
    report_path = work_root / "pilot" / "pilot_report.json"
    atomic_write_json(report_path, report)
    report_marker = store.commit_payload(
        report_path, "pilot_report", artifact_type="pilot_report",
        run_id="stage3_pilot", config_sha256=cfg_sha,
    )
    report["artifact_commit_ids"] = commit_ids + [
        f"{report_marker['artifact_id']}.gen{report_marker['generation']:06d}"
    ]
    log_event(
        "pilot_complete",
        dfr_wga=dfr_metrics["wga"],
        sdfr_wga=sdfr_metrics["wga"],
        lp_rule_b_wga=rule_b["wga"],
        ceiling_triggered=ceiling["triggered"],
    )
    return report
