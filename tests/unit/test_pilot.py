"""Unit tests for Stage 3 frozen-CLIP pilot, DFR/s-DFR, and ceiling-risk rule."""

from __future__ import annotations

import copy
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from wb_adapt.config import load_configs
from wb_adapt.data.preprocessing import normalize_batch, preprocess_to_uint8
from wb_adapt.experiments.pilot import (
    CEILING_RISK_THRESHOLD,
    PilotQualityGateError,
    _evaluate_ceiling_rule,
    build_pilot_plan,
    run_pilot,
)
from wb_adapt.storage.artifacts import ArtifactStore
from wb_adapt.storage.atomic import sha256_file


def _build_synthetic_repo(tmp_path: Path, repo_root: Path, n_per_group_train=10, n_per_group_val=20):
    syn_repo = tmp_path / "repo"
    shutil.copytree(
        repo_root,
        syn_repo,
        ignore=shutil.ignore_patterns("runs", "data_manifest", "artifacts_local", ".git", "__pycache__"),
    )
    cache_root = tmp_path / "cache"
    raw_dir = cache_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    work_root = tmp_path / "work"
    artifact_root = tmp_path / "artifacts"

    # Point local paths config to temp directories (keeping schema intact).
    paths_yaml = (
        'schema_version: "1.0"\n'
        "profile: local\n"
        f"work_root: {work_root.as_posix()}\n"
        f"artifact_root: {artifact_root.as_posix()}\n"
        f"dataset_cache: {cache_root.as_posix()}\n"
        f"ledger_path: {(syn_repo / 'runs' / 'execution_ledger.json').as_posix()}\n"
        "artifact_subdirs:\n"
        "  data: data\n"
        "  features: features\n"
        "  checkpoints: checkpoints\n"
        "  runs: runs\n"
        "  predictions: predictions\n"
        "  diagnostics: diagnostics\n"
        "  logs: logs\n"
        "  analysis: analysis\n"
        "  release: release\n"
    )
    (syn_repo / "configs" / "paths.local.yaml").write_text(paths_yaml, encoding="utf-8")

    def _write_split(split: str, n_per_group: int) -> tuple[Path, list[dict]]:
        images, ys, aas = [], [], []
        rows_meta = []
        idx = 0
        for y in (0, 1):
            for a in (0, 1):
                for i in range(n_per_group):
                    # Encode y in red channel (40 vs 210) and a in green channel (40 vs 210).
                    r_val = 210 if y == 1 else 40
                    g_val = 210 if a == 1 else 40
                    b_val = (i * 7) % 200 + 20
                    arr = np.zeros((48, 48, 3), dtype=np.uint8)
                    arr[:, :, 0] = r_val
                    arr[:, :, 1] = g_val
                    arr[:, :, 2] = b_val
                    buf = io.BytesIO()
                    Image.fromarray(arr).save(buf, format="PNG")
                    images.append(buf.getvalue())
                    ys.append(y)
                    aas.append(a)
                    rows_meta.append({"id": f"{split}:{idx:06d}", "group": f"{y},{a}"})
                    idx += 1
        out_path = raw_dir / f"{split}-00000-of-00001.parquet"
        pq.write_table(pa.table({"image": images, "label": ys, "place": aas}), out_path)
        return out_path, rows_meta

    train_p, _ = _write_split("train", n_per_group_train)
    val_p, val_rows = _write_split("validation", n_per_group_val)
    test_p = raw_dir / "test-00000-of-00001.parquet"
    test_p.write_bytes(b"sealed-test-parquet-bytes-never-parsed")

    half = n_per_group_val // 2
    sel_ids, dfr_ids = [], []
    for g in ("0,0", "0,1", "1,0", "1,1"):
        g_ids = [r["id"] for r in val_rows if r["group"] == g]
        sel_ids.extend(g_ids[:half])
        dfr_ids.extend(g_ids[half:])

    manifest_dir = syn_repo / "data_manifest"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    expected = {
        "schema_version": "1.0",
        "dataset": {"repository": "grodino/waterbirds", "revision": "test"},
        "parquet_sha256": {
            train_p.name: sha256_file(train_p),
            val_p.name: sha256_file(val_p),
            test_p.name: sha256_file(test_p),
        },
        "groups": {
            "train": {"total": 4 * n_per_group_train},
            "validation": {"total": 4 * n_per_group_val},
        },
        "validation_partition": {
            "seed": 20261211,
            "selection_half": {"total": len(sel_ids)},
            "dfr_half": {"total": len(dfr_ids)},
        },
    }
    (manifest_dir / "expected_dataset.json").write_text(json.dumps(expected), encoding="utf-8")
    (manifest_dir / "validation_split.json").write_text(
        json.dumps({"selection_half_ids": sel_ids, "dfr_half_ids": dfr_ids}),
        encoding="utf-8",
    )
    cfg = load_configs(syn_repo, "local")
    return syn_repo, cfg, work_root, artifact_root


def _fake_processor(images, return_tensors="np"):
    arrs = []
    for im in images:
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        arrs.append(normalize_batch(preprocess_to_uint8(buf.getvalue())))
    return {"pixel_values": np.stack(arrs)}


def _fake_extract_fn(_model, pixel_batch, _device="cpu"):
    n = pixel_batch.shape[0]
    feats = np.zeros((n, 512), dtype=np.float32)
    # Channel 0 mean reflects y, channel 1 mean reflects a.
    feats[:, 0] = pixel_batch[:, 0].mean(axis=(1, 2))
    feats[:, 1] = pixel_batch[:, 1].mean(axis=(1, 2))
    feats[:, 2] = 0.5
    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    return (feats / norms).astype(np.float32)


def test_pilot_end_to_end_synthetic(tmp_path, repo_root):
    syn_repo, cfg, work_root, artifact_root = _build_synthetic_repo(tmp_path, repo_root)

    report = run_pilot(
        syn_repo,
        cfg,
        load_model_fn=lambda _mid, _rev: (object(), _fake_processor),
        extract_fn=_fake_extract_fn,
        batch_size=16,
    )

    assert report["stage"] == 3
    assert report["test_access"] == {"permitted": False, "test_parsed": False}
    assert report["preprocessing_equivalence"]["checked"] is True
    assert report["preprocessing_equivalence"]["max_abs_diff"] < 1e-4
    assert report["features"]["train"]["feature_dim"] == 512
    assert report["features"]["train"]["reused_cache"] is False
    assert 1 <= report["linear_probe"]["rule_a_epoch"] <= 20
    assert 1 <= report["linear_probe"]["rule_b_epoch"] <= 20
    assert report["dfr"]["selection_half_metrics"]["wga"] >= 0.90
    assert report["s_dfr"]["selection_half_metrics"]["wga"] >= 0.90
    assert report["ceiling_risk"]["triggered"] is True
    assert "downgrade H1a" in report["ceiling_risk"]["protocol_action"]

    # Second run reuses the verified feature cache.
    report2 = run_pilot(
        syn_repo,
        cfg,
        load_model_fn=lambda _mid, _rev: (object(), _fake_processor),
        extract_fn=_fake_extract_fn,
        skip_equiv_check=True,
    )
    assert report2["features"]["train"]["reused_cache"] is True
    assert report2["features"]["validation"]["reused_cache"] is True

    # Committed artifacts verify cleanly through ArtifactStore; audit log has no test access.
    store = ArtifactStore(work_root, artifact_root)
    committed_path, marker = store.read_committed("pilot_report")
    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    assert committed["kind"] == "frozen_clip_pilot_report"
    assert marker["artifact_type"] == "pilot_report"
    audit_path = work_root / "access_audit.jsonl"
    if audit_path.is_file():
        audit_lines = audit_path.read_text(encoding="utf-8").splitlines()
        assert all('"split": "test"' not in line for line in audit_lines)


def test_ceiling_rule_threshold_behavior():
    below = _evaluate_ceiling_rule(0.899)
    assert below["threshold"] == CEILING_RISK_THRESHOLD
    assert below["triggered"] is False
    assert "no ceiling downgrade" in below["protocol_action"]

    at_thresh = _evaluate_ceiling_rule(0.90)
    assert at_thresh["triggered"] is True


def test_pilot_rejects_overlapping_validation_halves(tmp_path, repo_root):
    syn_repo, cfg, _, _ = _build_synthetic_repo(tmp_path, repo_root)
    vpath = syn_repo / "data_manifest" / "validation_split.json"
    v = json.loads(vpath.read_text(encoding="utf-8"))
    v["dfr_half_ids"][0] = v["selection_half_ids"][0]
    vpath.write_text(json.dumps(v), encoding="utf-8")

    with pytest.raises(PilotQualityGateError, match="overlap"):
        run_pilot(
            syn_repo,
            cfg,
            load_model_fn=lambda _m, _r: (object(), _fake_processor),
            extract_fn=_fake_extract_fn,
        )


def test_pilot_rejects_equivalence_mismatch(tmp_path, repo_root):
    syn_repo, cfg, _, _ = _build_synthetic_repo(tmp_path, repo_root)

    def bad_processor(images, return_tensors="np"):
        out = _fake_processor(images, return_tensors=return_tensors)
        out["pixel_values"] = out["pixel_values"] + 0.5
        return out

    with pytest.raises(PilotQualityGateError, match="equivalence"):
        run_pilot(
            syn_repo,
            cfg,
            load_model_fn=lambda _m, _r: (object(), bad_processor),
            extract_fn=_fake_extract_fn,
        )


def test_pilot_rejects_non_finite_features(tmp_path, repo_root):
    syn_repo, cfg, _, _ = _build_synthetic_repo(tmp_path, repo_root)

    def nan_extract(_model, pixel_batch, _device="cpu"):
        arr = _fake_extract_fn(_model, pixel_batch)
        arr[0, 0] = np.nan
        return arr

    with pytest.raises(PilotQualityGateError, match="non-finite"):
        run_pilot(
            syn_repo,
            cfg,
            load_model_fn=lambda _m, _r: (object(), _fake_processor),
            extract_fn=nan_extract,
            skip_equiv_check=True,
        )


def test_build_pilot_plan_dry_run(repo_root, cfg):
    plan = build_pilot_plan(repo_root, cfg)
    assert plan["stage"] == 3
    assert plan["validation_partition"] == {"selection_half": 601, "dfr_half": 598}
    assert plan["ceiling_risk_threshold"] == 0.90
    assert plan["test_access_permitted"] is False
    assert plan["feature_dim"] == 512
