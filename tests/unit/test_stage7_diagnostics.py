"""Unit tests for Stage 7 DFR, s-DFR, head serialization, and representation drift."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from wb_adapt.config import load_configs
from wb_adapt.diagnostics.dfr import DFRClassifier
from wb_adapt.diagnostics.drift import (
    compute_representation_drift,
    predict_with_serialized_dfr,
    serialize_dfr_head,
)
from wb_adapt.experiments.diagnostics_runner import (
    build_diagnostics_queue,
    fit_lp_frozen_reference,
    run_diagnostics,
)
from wb_adapt.features.cache import save_features
from wb_adapt.storage.artifacts import ArtifactStore
from wb_adapt.storage.atomic import atomic_write_json
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.workload import materialize_all_runs


def test_representation_drift_zero_and_positive():
    rng = np.random.Generator(np.random.PCG64(5))
    f0 = rng.normal(0.0, 1.0, size=(20, 16))
    groups = ["0,0"] * 5 + ["0,1"] * 5 + ["1,0"] * 5 + ["1,1"] * 5

    zero = compute_representation_drift(f0, f0, groups)
    assert zero["exploratory"] is True
    assert zero["overall"] == pytest.approx(0.0, abs=1e-7)
    assert all(v == pytest.approx(0.0, abs=1e-7) for v in zero["per_group"].values())

    f1 = -f0
    opp = compute_representation_drift(f0, f1, groups)
    assert opp["overall"] == pytest.approx(2.0, abs=1e-7)


def test_serialized_dfr_matches_classifier_predictions():
    rng = np.random.Generator(np.random.PCG64(13))
    rows, feats = [], []
    for y in (0, 1):
        for a in (0, 1):
            for _ in range(35):
                rows.append({"id": "x", "group": f"{y},{a}", "y": y, "a": a})
                v = rng.normal(0.0, 0.1, size=8)
                v[0] += 3.0 * y
                v[1] += 2.0 * a
                feats.append(v)
    feats_arr = np.asarray(feats, dtype=np.float32)
    clf = DFRClassifier(target="class").fit(rows, feats_arr)
    head = serialize_dfr_head(clf)
    assert np.array_equal(clf.predict(feats_arr), predict_with_serialized_dfr(head, feats_arr))


def test_run_diagnostics_and_lp_reference(tmp_path, repo_root):
    syn_repo = tmp_path / "repo"
    shutil.copytree(
        repo_root, syn_repo,
        ignore=shutil.ignore_patterns("runs", "artifacts_local", ".git", "__pycache__"),
    )
    work_root = tmp_path / "work"
    art_root = tmp_path / "artifacts"
    ledger_path = syn_repo / "runs" / "execution_ledger.json"
    paths_yaml = (
        'schema_version: "1.0"\n'
        "profile: local\n"
        f"work_root: {work_root.as_posix()}\n"
        f"artifact_root: {art_root.as_posix()}\n"
        f"dataset_cache: {(tmp_path / 'cache').as_posix()}\n"
        f"ledger_path: {ledger_path.as_posix()}\n"
        "artifact_subdirs:\n"
        "  data: data\n  features: features\n  checkpoints: checkpoints\n"
        "  runs: runs\n  predictions: predictions\n  diagnostics: diagnostics\n"
        "  logs: logs\n  analysis: analysis\n  release: release\n"
    )
    (syn_repo / "configs" / "paths.local.yaml").write_text(paths_yaml, encoding="utf-8")
    cfg = load_configs(syn_repo, "local")
    defs = materialize_all_runs(cfg.protocol)
    ledger = ExecutionLedger.create(ledger_path, defs)

    vs = json.loads((syn_repo / "data_manifest" / "validation_split.json").read_text())
    va_ids = vs["selection_half_ids"] + vs["dfr_half_ids"]
    va_g = ["0,0"] * 234 + ["0,1"] * 233 + ["1,0"] * 67 + ["1,1"] * 67 + ["0,0"] * 233 + ["0,1"] * 233 + ["1,0"] * 66 + ["1,1"] * 66
    va_y = [int(g.split(",")[0]) for g in va_g]
    va_a = [int(g.split(",")[1]) for g in va_g]
    rng = np.random.Generator(np.random.PCG64(99))
    va_feats = rng.normal(0.0, 0.05, size=(len(va_ids), 512)).astype(np.float32)
    va_feats[:, 0] += np.array(va_y, dtype=np.float32) * 2.0
    va_feats[:, 1] += np.array(va_a, dtype=np.float32) * 2.0

    feat_dir = work_root / "features"
    save_features(feat_dir / "frozen_clip_train.npz", ["t0"], ["0,0"], [0], [0], np.zeros((1, 512), dtype=np.float32), {})
    save_features(feat_dir / "frozen_clip_validation.npz", va_ids, va_g, va_y, va_a, va_feats, {})

    # Mark one core lora_16 run succeeded with a dummy checkpoint + manifest.
    target = "core__lora_16__level_005__replicate_1__erm"
    ledger.transition(target, "queued")
    ledger.transition(target, "running")
    ckpt_p = work_root / "runs" / target / "checkpoints" / "best_shared_ep05.pt"
    ckpt_p.parent.mkdir(parents=True, exist_ok=True)
    ckpt_p.write_bytes(b"ckpt")
    atomic_write_json(
        work_root / "runs" / target / "manifest.json",
        {
            "run_id": target,
            "config_sha256": "1" * 64,
            "selection": {
                "rule_a_epoch": 5,
                "rule_b_epoch": 5,
                "rule_a_checkpoint": str(ckpt_p),
                "rule_b_checkpoint": str(ckpt_p),
                "shared_checkpoint": True,
            },
        },
    )
    ledger.mark_success(
        target,
        evidence={
            "result_schema_valid": True,
            "required_artifacts_verified": True,
            "commit_marker_ids": ["m1"],
            "quality_gates_passed": True,
        },
    )

    q = build_diagnostics_queue(syn_repo, cfg)
    assert q["ready_pending"] == 1
    assert q["total_encoder_runs_targeted"] == 120

    def fake_ckpt_extract(**_kw):
        f = va_feats[601:].copy()
        f[:, 2] += 0.2
        return f

    res = run_diagnostics(
        syn_repo, cfg, blocks=["core"], extract_ckpt_fn=fake_ckpt_extract, device="cpu"
    )
    assert res["executed_this_call"] == [target]
    diag = json.loads((work_root / "diagnostics" / f"{target}__diagnostics.json").read_text())
    assert diag["shared_checkpoint"] is True
    assert diag["drift_rule_b"]["exploratory"] is True
    assert diag["drift_rule_b"]["overall"] > 0.0
    assert (work_root / "diagnostics" / "lp_frozen_reference.json").is_file()

    # Running LP reference again reuses existing file.
    ref = fit_lp_frozen_reference(syn_repo, cfg)
    assert ref["representation_drift"]["overall"] == 0.0
