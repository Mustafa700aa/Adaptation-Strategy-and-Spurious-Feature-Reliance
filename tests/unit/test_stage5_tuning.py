"""Unit tests for Stage 5 learning-rate tuning and freeze."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from wb_adapt.config import load_configs
from wb_adapt.experiments.tuning import (
    TuningError,
    best_tuning_score,
    build_tuning_queue,
    ensure_frozen_features,
    load_frozen_learning_rates,
    run_tuning,
    select_arm_learning_rate,
)
from wb_adapt.features.cache import save_features
from wb_adapt.storage.artifacts import ArtifactStore
from wb_adapt.storage.atomic import atomic_write_json
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.workload import materialize_all_runs


def test_best_tuning_score_earliest_tie_break():
    history = [
        {"epoch": 1, "tdwa": 0.80, "wga": 0.40},  # 0.60
        {"epoch": 2, "tdwa": 0.90, "wga": 0.60},  # 0.75
        {"epoch": 3, "tdwa": 0.80, "wga": 0.70},  # 0.75 (tie -> epoch 2 wins)
    ]
    score, ep, _ = best_tuning_score(history)
    assert score == pytest.approx(0.75)
    assert ep == 2


def test_select_arm_learning_rate_smaller_lr_tie_break():
    res = select_arm_learning_rate(
        "lora_16",
        {
            1.0e-4: {4701: 0.80, 4702: 0.70},  # mean 0.75
            5.0e-5: {4701: 0.78, 4702: 0.72},  # mean 0.75 -> smaller LR wins
        },
    )
    assert res["selected_lr"] == pytest.approx(5.0e-5)
    assert res["best_mean_score"] == pytest.approx(0.75)


def _setup_tuning_workspace(tmp_path: Path, repo_root: Path):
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
    ExecutionLedger.create(ledger_path, defs)

    maj = json.loads((syn_repo / "data_manifest" / "subsets" / "majority_train_ids.json").read_text())
    rep1 = json.loads((syn_repo / "data_manifest" / "subsets" / "replicate_1.json").read_text())
    tr_ids, tr_g, tr_y, tr_a = [], [], [], []
    for g in ("0,0", "1,1"):
        for iid in maj["majority_group_ids"][g]:
            y, a = (int(x) for x in g.split(","))
            tr_ids.append(iid); tr_g.append(g); tr_y.append(y); tr_a.append(a)
    for g in ("0,1", "1,0"):
        for iid in rep1["levels"]["100"][g]:
            y, a = (int(x) for x in g.split(","))
            tr_ids.append(iid); tr_g.append(g); tr_y.append(y); tr_a.append(a)

    rng = np.random.Generator(np.random.PCG64(11))
    tr_feats = rng.normal(0.0, 0.1, size=(len(tr_ids), 512)).astype(np.float32)
    tr_feats[:, 0] += np.array(tr_y, dtype=np.float32) * 2.0

    vs = json.loads((syn_repo / "data_manifest" / "validation_split.json").read_text())
    va_ids = vs["selection_half_ids"] + vs["dfr_half_ids"]
    va_g = ["0,0"] * 467 + ["0,1"] * 466 + ["1,0"] * 133 + ["1,1"] * 133
    va_y = [int(g.split(",")[0]) for g in va_g]
    va_a = [int(g.split(",")[1]) for g in va_g]
    va_feats = rng.normal(0.0, 0.1, size=(len(va_ids), 512)).astype(np.float32)
    va_feats[:, 0] += np.array(va_y, dtype=np.float32) * 2.0

    feat_dir = work_root / "features"
    tr_p = save_features(feat_dir / "frozen_clip_train.npz", tr_ids, tr_g, tr_y, tr_a, tr_feats, {"split": "train"})
    va_p = save_features(feat_dir / "frozen_clip_validation.npz", va_ids, va_g, va_y, va_a, va_feats, {"split": "validation"})

    store = ArtifactStore(work_root, art_root)
    for aid, p, atype in (
        ("pilot_frozen_clip_train_features", tr_p, "features"),
        ("pilot_frozen_clip_train_meta", feat_dir / "frozen_clip_train.meta.json", "metadata"),
        ("pilot_frozen_clip_validation_features", va_p, "features"),
        ("pilot_frozen_clip_validation_meta", feat_dir / "frozen_clip_validation.meta.json", "metadata"),
    ):
        store.commit_payload(p, aid, artifact_type=atype)

    return syn_repo, cfg, work_root, art_root


def test_ensure_frozen_features_restores_from_drive(tmp_path, repo_root):
    syn_repo, cfg, work_root, _ = _setup_tuning_workspace(tmp_path, repo_root)
    shutil.rmtree(work_root / "features")
    tr_p, va_p = ensure_frozen_features(syn_repo, cfg)
    assert tr_p.is_file() and va_p.is_file()


def test_run_tuning_partial_resume_and_freeze_all_24(tmp_path, repo_root):
    syn_repo, cfg, work_root, art_root = _setup_tuning_workspace(tmp_path, repo_root)

    with pytest.raises(TuningError, match="frozen learning rates not found"):
        load_frozen_learning_rates(syn_repo, cfg)

    # Phase 1: run only 4 LP tuning runs.
    res1 = run_tuning(syn_repo, cfg, arms=["lp"], limit=4)
    assert len(res1["executed_this_call"]) == 4
    assert res1["tuning_succeeded"] == 4
    assert res1["frozen"] is False

    # Phase 2: finish remaining 4 LP tuning runs.
    res2 = run_tuning(syn_repo, cfg, arms=["lp"])
    assert len(res2["executed_this_call"]) == 4
    assert res2["tuning_succeeded"] == 8
    assert res2["frozen"] is False

    # Phase 3: run the 16 encoder tuning runs with a synthetic encoder runner.
    def fake_encoder_runner(*, repo_root, cfg, defn, learning_rates, data_access, ledger, gradient_checkpointing):
        ledger.transition(defn.run_id, "queued")
        ledger.transition(defn.run_id, "running")
        run_dir = work_root / "runs" / defn.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        # Prefer smaller candidate LR deterministically to test selection.
        cand = float(defn.lr_candidate)
        bonus = 0.05 if cand in (5.0e-5, 5.0e-6) else 0.01
        hist = [
            {"epoch": 1, "tdwa": 0.85 + bonus, "wga": 0.55 + bonus},
            {"epoch": 2, "tdwa": 0.86 + bonus, "wga": 0.58 + bonus},
        ]
        p = run_dir / "per_epoch_validation.json"
        atomic_write_json(p, hist)
        store = ArtifactStore(work_root, art_root)
        m = store.commit_payload(p, f"{defn.run_id}__per_epoch", artifact_type="metrics")
        cid = f"{m['artifact_id']}.gen{m['generation']:06d}"
        ledger.mark_success(
            defn.run_id,
            evidence={
                "result_schema_valid": True,
                "required_artifacts_verified": True,
                "commit_marker_ids": [cid],
                "quality_gates_passed": True,
            },
        )
        return {"ok": True}

    res3 = run_tuning(syn_repo, cfg, run_encoder_fn=fake_encoder_runner)
    assert len(res3["executed_this_call"]) == 16
    assert res3["tuning_succeeded"] == 24
    assert res3["frozen"] is True

    frozen = load_frozen_learning_rates(syn_repo, cfg)
    assert set(frozen) == {"lp", "lora_4", "lora_16", "lora_64", "full_ft"}
    assert frozen["lora_4"]["adapter"] == pytest.approx(5.0e-5)
    assert frozen["lora_16"]["adapter"] == pytest.approx(5.0e-5)
    assert frozen["lora_64"]["adapter"] == pytest.approx(5.0e-5)
    assert frozen["full_ft"]["encoder"] == pytest.approx(5.0e-6)
    assert frozen["full_ft"]["head"] == pytest.approx(1.0e-3)


def test_build_tuning_queue_counts_24(repo_root, cfg):
    q = build_tuning_queue(repo_root, cfg)
    assert q["stage"] == 5
    assert q["total_tuning_runs"] == 24
    assert q["test_data_in_tuning"] == "never"
