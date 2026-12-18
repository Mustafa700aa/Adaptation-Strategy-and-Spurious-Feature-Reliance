"""Stage 9 one-time post-freeze test evaluation (requires verified protocol freeze)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import constants
from ..config import AllConfigs
from ..data import dataset, integrity
from ..data.preprocessing import CLIP_MEAN, CLIP_STD, normalize_batch, preprocess_to_uint8
from ..diagnostics.drift import predict_with_serialized_dfr
from ..identifiers import RunDefinition
from ..logging import log_event
from ..metrics.classification import classification_report
from ..models.clip import extract_embeddings, load_pinned_clip
from ..storage.artifacts import ArtifactStore, ArtifactVerificationError
from ..storage.atomic import atomic_write_json, sha256_file
from ..storage.release_gate import FrozenTestEvaluation, ReleaseGate
from ..storage.sealed_test import AccessAudit
from ..training.models import build_arm_model, load_trainable_state_dict
from ..workload import materialize_all_runs
from .diagnostics_runner import resolve_checkpoint_path


class TestEvaluationError(RuntimeError):
    """Raised when Stage 9 test evaluation fails gates or execution."""


def _artifact_root_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["artifact_root"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _eval_runs(protocol: dict[str, Any]) -> list[RunDefinition]:
    return [
        d for d in materialize_all_runs(protocol)
        if d.block in ("core", "sensitivity")
    ]


def _load_json_or_store(
    local_path: Path, store: ArtifactStore, artifact_id: str
) -> dict[str, Any]:
    if local_path.is_file():
        with local_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    committed, _ = store.read_committed(artifact_id)
    with committed.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _eval_encoder_checkpoint_on_test(
    *,
    arm: str,
    seed: int,
    ckpt_path: Path,
    images_u8: np.ndarray,
    device: str = "cpu",
    batch_size: int = 64,
    local_files_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (original_head_preds, 512d_l2_normalized_embeddings) on test images."""
    import torch
    import torch.nn.functional as F

    model, _ = build_arm_model(
        arm, head_seed=seed, local_files_only=local_files_only
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    load_trainable_state_dict(model, ckpt.get("model_state_dict", ckpt))
    model = model.to(device)
    model.eval()

    mean_t = torch.tensor(CLIP_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(CLIP_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    use_amp = device.startswith("cuda")
    preds: list[int] = []
    emb_chunks: list[np.ndarray] = []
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
                logits = model.head(emb.to(dtype=model.head.weight.dtype))
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            emb_chunks.append(emb.cpu().numpy().astype(np.float32))
    return np.asarray(preds, dtype=int), np.concatenate(emb_chunks, axis=0)


def _extract_frozen_test_embeddings(
    images_u8: np.ndarray, *, device: str = "cpu", batch_size: int = 64
) -> np.ndarray:
    model, _ = load_pinned_clip(local_files_only=True)
    model = model.to(device)
    chunks: list[np.ndarray] = []
    for i in range(0, len(images_u8), batch_size):
        pixel = np.stack([normalize_batch(img) for img in images_u8[i : i + batch_size]])
        chunks.append(extract_embeddings(model, pixel, device))
    return np.concatenate(chunks, axis=0)


def build_test_eval_plan(repo_root: str | Path, cfg: AllConfigs) -> dict[str, Any]:
    """Dry-run check of protocol freeze and evaluation queue without touching test."""
    root = Path(repo_root).resolve()
    freeze_path = root / "release" / "protocol_freeze.json"
    work_root = Path(cfg.paths["work_root"])
    audit = AccessAudit(work_root / "access_audit.jsonl")
    gate_ok = False
    freeze_tag = None
    gate_error = None
    try:
        cap = ReleaseGate.verify_and_issue(freeze_path, audit)
        gate_ok = True
        freeze_tag = cap.freeze_tag
    except Exception as exc:
        gate_error = str(exc)

    runs = _eval_runs(cfg.protocol)
    return {
        "stage": 9,
        "profile": cfg.profile,
        "freeze_record_path": str(freeze_path),
        "release_gate_satisfied": gate_ok,
        "freeze_tag": freeze_tag,
        "gate_error": gate_error,
        "runs_to_evaluate": len(runs),
    }


def run_test_evaluation(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    extract_frozen_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    eval_ckpt_fn: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
    device: str | None = None,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Execute one-time post-freeze evaluation on the unsealed test split."""
    t0 = time.time()
    root = Path(repo_root).resolve()
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(root, cfg))
    audit = AccessAudit(work_root / "access_audit.jsonl")

    freeze_path = root / "release" / "protocol_freeze.json"
    cap = ReleaseGate.verify_and_issue(freeze_path, audit)
    frozen_eval = FrozenTestEvaluation(cap, audit)

    expected_path = root / "data_manifest" / "expected_dataset.json"
    with expected_path.open("r", encoding="utf-8") as fh:
        expected = json.load(fh)

    test_parquet = dataset.local_parquet_path(Path(cfg.paths["dataset_cache"]), "test")
    test_sha = expected["parquet_sha256"][test_parquet.name]
    rows = frozen_eval.load_test_split(test_parquet, test_sha)
    integrity.verify_split_counts(rows, "test", expected)

    test_ids = [str(r["id"]) for r in rows]
    test_groups = [str(r["group"]) for r in rows]
    test_y = np.array([int(r["y"]) for r in rows], dtype=int)
    test_a = np.array([int(r["a"]) for r in rows], dtype=int)
    test_u8 = np.stack([preprocess_to_uint8(r["image_bytes"]) for r in rows]).astype(np.uint8)

    if device is None:
        try:
            import torch
            active_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            active_device = "cpu"
    else:
        active_device = device

    frozen_extractor = extract_frozen_fn or (
        lambda imgs: _extract_frozen_test_embeddings(imgs, device=active_device, batch_size=batch_size)
    )
    frozen_test_feats = frozen_extractor(test_u8)
    if frozen_test_feats.shape != (len(rows), int(cfg.model["feature_dim"])):
        raise TestEvaluationError(f"unexpected frozen test feature shape {frozen_test_feats.shape}")

    lp_ref = _load_json_or_store(
        work_root / "diagnostics" / "lp_frozen_reference.json",
        store,
        "lp_frozen_reference",
    )
    lp_ref_dfr_pred = predict_with_serialized_dfr(lp_ref["dfr_head"], frozen_test_feats)
    lp_ref_sdfr_pred = predict_with_serialized_dfr(lp_ref["sdfr_head"], frozen_test_feats)
    lp_ref_test = {
        "dfr": classification_report(test_y, lp_ref_dfr_pred, test_groups),
        "s_dfr": classification_report(test_a, lp_ref_sdfr_pred, test_groups),
    }

    pred_dir = root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    test_results_dir = work_root / "test_results"
    test_results_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        pred_dir / "lp_frozen_reference.npz",
        ids=np.array(test_ids),
        groups=np.array(test_groups),
        y=test_y,
        a=test_a,
        dfr_pred=lp_ref_dfr_pred,
        sdfr_pred=lp_ref_sdfr_pred,
    )
    lp_ref_path = test_results_dir / "lp_frozen_reference_test.json"
    atomic_write_json(lp_ref_path, lp_ref_test)

    ckpt_evaluator = eval_ckpt_fn or _eval_encoder_checkpoint_on_test
    checksums: dict[str, str] = {
        "lp_frozen_reference.npz": sha256_file(pred_dir / "lp_frozen_reference.npz"),
        "lp_frozen_reference_test.json": sha256_file(lp_ref_path),
    }
    runs_summary: dict[str, Any] = {}
    encoder_idx = 0

    for defn in _eval_runs(cfg.protocol):
        res_path = test_results_dir / f"{defn.run_id}.json"
        pred_path = pred_dir / f"{defn.run_id}.npz"
        manifest = _load_json_or_store(
            work_root / "runs" / defn.run_id / "manifest.json",
            store,
            f"{defn.run_id}__manifest",
        )
        sel = manifest["selection"]
        shared = bool(sel.get("shared_checkpoint"))

        if defn.run_type == "lp_fit":
            ckpt_a = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_a_checkpoint"])
            with np.load(ckpt_a) as da:
                pred_a = (frozen_test_feats @ da["W"] + da["b"]).argmax(axis=1).astype(int)
            if shared:
                pred_b = pred_a
            else:
                ckpt_b = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_b_checkpoint"])
                with np.load(ckpt_b) as db:
                    pred_b = (frozen_test_feats @ db["W"] + db["b"]).argmax(axis=1).astype(int)

            dfr_a_pred = lp_ref_dfr_pred
            dfr_b_pred = lp_ref_dfr_pred
            sdfr_b_pred = lp_ref_sdfr_pred
            rep_a = classification_report(test_y, pred_a, test_groups)
            rep_b = classification_report(test_y, pred_b, test_groups)
            dfr_a_rep = lp_ref_test["dfr"]
            dfr_b_rep = lp_ref_test["dfr"]
            sdfr_b_rep = lp_ref_test["s_dfr"]
        else:
            diag = _load_json_or_store(
                work_root / "diagnostics" / f"{defn.run_id}__diagnostics.json",
                store,
                f"{defn.run_id}__diagnostics",
            )
            seed = int(defn.training_seed or defn.tuning_seed)
            ckpt_b = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_b_checkpoint"])
            pred_b, feats_b = ckpt_evaluator(
                arm=defn.arm, seed=seed, ckpt_path=ckpt_b,
                images_u8=test_u8, device=active_device,
                batch_size=batch_size,
                local_files_only=(encoder_idx > 0 and eval_ckpt_fn is None),
            )
            encoder_idx += 1
            dfr_b_pred = predict_with_serialized_dfr(diag["dfr_rule_b"], feats_b)
            sdfr_b_pred = predict_with_serialized_dfr(diag["sdfr_rule_b"], feats_b)

            if shared:
                pred_a = pred_b
                dfr_a_pred = dfr_b_pred
            else:
                ckpt_a = resolve_checkpoint_path(store, work_root, defn.run_id, sel["rule_a_checkpoint"])
                pred_a, feats_a = ckpt_evaluator(
                    arm=defn.arm, seed=seed, ckpt_path=ckpt_a,
                    images_u8=test_u8, device=active_device,
                    batch_size=batch_size,
                    local_files_only=(eval_ckpt_fn is None),
                )
                dfr_a_pred = predict_with_serialized_dfr(diag["dfr_rule_a"], feats_a)

            rep_a = classification_report(test_y, pred_a, test_groups)
            rep_b = classification_report(test_y, pred_b, test_groups)
            dfr_a_rep = classification_report(test_y, dfr_a_pred, test_groups)
            dfr_b_rep = classification_report(test_y, dfr_b_pred, test_groups)
            sdfr_b_rep = classification_report(test_a, sdfr_b_pred, test_groups)

        np.savez_compressed(
            pred_path,
            ids=np.array(test_ids),
            groups=np.array(test_groups),
            y=test_y,
            a=test_a,
            pred_rule_a=pred_a,
            pred_rule_b=pred_b,
            dfr_pred_rule_a=dfr_a_pred,
            dfr_pred_rule_b=dfr_b_pred,
            sdfr_pred_rule_b=sdfr_b_pred,
        )
        run_res = {
            "run_id": defn.run_id,
            "block": defn.block,
            "arm": defn.arm,
            "level_pct": defn.level_pct,
            "replicate": defn.replicate,
            "loss": defn.loss,
            "freeze_tag": cap.freeze_tag,
            "rule_a": {
                "head": rep_a,
                "dfr": dfr_a_rep,
                "recovery_gap": float(dfr_a_rep["wga"] - rep_a["wga"]),
            },
            "rule_b": {
                "head": rep_b,
                "dfr": dfr_b_rep,
                "recovery_gap": float(dfr_b_rep["wga"] - rep_b["wga"]),
                "s_dfr": sdfr_b_rep,
            },
        }
        atomic_write_json(res_path, run_res)
        store.commit_payload(
            pred_path, f"{defn.run_id}__test_predictions",
            artifact_type="predictions", run_id=defn.run_id,
        )
        store.commit_payload(
            res_path, f"{defn.run_id}__test_result",
            artifact_type="test_result", run_id=defn.run_id,
        )
        checksums[f"predictions/{pred_path.name}"] = sha256_file(pred_path)
        checksums[f"test_results/{res_path.name}"] = sha256_file(res_path)
        runs_summary[defn.run_id] = run_res

    summary_payload = {
        "schema_version": "1.0",
        "freeze_tag": cap.freeze_tag,
        "freeze_commit": cap.freeze_commit,
        "release_record_sha256": cap.release_record_sha256,
        "test_count": len(rows),
        "lp_frozen_reference": lp_ref_test,
        "runs": runs_summary,
        "elapsed_seconds": float(time.time() - t0),
    }
    summary_path = test_results_dir / "test_eval_summary.json"
    atomic_write_json(summary_path, summary_payload)
    store.commit_payload(
        summary_path, "test_eval_summary", artifact_type="test_summary", run_id="stage9_test",
    )
    checksums["test_eval_summary.json"] = sha256_file(summary_path)
    atomic_write_json(root / "release" / "artifact_checksums.json", checksums)
    log_event("test_evaluation_complete", runs=len(runs_summary), freeze_tag=cap.freeze_tag)
    return {
        "stage": 9,
        "freeze_tag": cap.freeze_tag,
        "test_count": len(rows),
        "evaluated_runs": len(runs_summary),
        "summary_path": str(summary_path),
    }
