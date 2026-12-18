"""Unit tests for Stage 6 (core grid) and Stage 8 (sensitivity grid)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from wb_adapt.config import load_configs
from wb_adapt.experiments.grid import GridExecutionError, build_grid_queue, run_grid
from wb_adapt.storage.atomic import atomic_write_json
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.workload import materialize_all_runs


def _setup_grid_repo(tmp_path: Path, repo_root: Path, *, with_frozen_lrs: bool = True):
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

    feat_dir = work_root / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        (feat_dir / f"frozen_clip_{split}.npz").write_bytes(b"stub")
        (feat_dir / f"frozen_clip_{split}.meta.json").write_text("{}", encoding="utf-8")

    if with_frozen_lrs:
        atomic_write_json(
            ledger_path.parent / "frozen_learning_rates.json",
            {
                "frozen_learning_rates": {
                    "lp": {"head": 1e-3},
                    "lora_4": {"adapter": 5e-5, "head": 1e-3},
                    "lora_16": {"adapter": 5e-5, "head": 1e-3},
                    "lora_64": {"adapter": 5e-5, "head": 1e-3},
                    "full_ft": {"encoder": 5e-6, "head": 1e-3},
                }
            },
        )
    return syn_repo, cfg


def test_core_queue_orders_endpoints_first(repo_root, cfg):
    q = build_grid_queue(repo_root, cfg, block="core")
    assert q["stage"] == 6
    assert q["total_runs"] == 100
    levels = [item["level_pct"] for item in q["queue"]]
    first_25 = levels.index(25)
    assert set(levels[:first_25]) == {100, 5}
    assert set(levels[first_25:]) == {25, 10}


def test_sensitivity_queue_counts_50(repo_root, cfg):
    q = build_grid_queue(repo_root, cfg, block="sensitivity")
    assert q["stage"] == 8
    assert q["total_runs"] == 50
    assert {item["level_pct"] for item in q["queue"]} == {100, 5}
    assert all(item["loss"] == "class_weighted" for item in q["queue"])


def test_run_grid_requires_frozen_lrs(tmp_path, repo_root):
    syn_repo, cfg = _setup_grid_repo(tmp_path, repo_root, with_frozen_lrs=False)
    with pytest.raises(GridExecutionError, match="Stage 5"):
        run_grid(syn_repo, cfg, block="core")


def test_run_grid_core_and_sensitivity_partial_resume(tmp_path, repo_root):
    syn_repo, cfg = _setup_grid_repo(tmp_path, repo_root, with_frozen_lrs=True)
    seen_lrs = {}

    def fake_lp(*, defn, learning_rate, ledger, **_kw):
        seen_lrs[defn.run_id] = learning_rate
        ledger.transition(defn.run_id, "queued")
        ledger.transition(defn.run_id, "running")
        ledger.mark_success(
            defn.run_id,
            evidence={
                "result_schema_valid": True,
                "required_artifacts_verified": True,
                "commit_marker_ids": ["m1"],
                "quality_gates_passed": True,
            },
        )
        return {"ok": True}

    def fake_enc(*, defn, learning_rates, ledger, **_kw):
        seen_lrs[defn.run_id] = learning_rates
        ledger.transition(defn.run_id, "queued")
        ledger.transition(defn.run_id, "running")
        ledger.mark_success(
            defn.run_id,
            evidence={
                "result_schema_valid": True,
                "required_artifacts_verified": True,
                "commit_marker_ids": ["m1"],
                "quality_gates_passed": True,
            },
        )
        return {"ok": True}

    r1 = run_grid(
        syn_repo, cfg, block="core", levels=[100, 5], limit=10,
        run_lp_fn=fake_lp, run_encoder_fn=fake_enc,
    )
    assert len(r1["executed_this_call"]) == 10
    assert r1["block_succeeded"] == 10
    assert r1["complete"] is False

    r2 = run_grid(
        syn_repo, cfg, block="core",
        run_lp_fn=fake_lp, run_encoder_fn=fake_enc,
    )
    assert len(r2["executed_this_call"]) == 90
    assert r2["block_succeeded"] == 100
    assert r2["complete"] is True

    rs = run_grid(
        syn_repo, cfg, block="sensitivity",
        run_lp_fn=fake_lp, run_encoder_fn=fake_enc,
    )
    assert rs["block_succeeded"] == 50
    assert rs["complete"] is True
    assert seen_lrs["sensitivity__full_ft__level_005__replicate_1__class_weighted"] == {
        "encoder": 5e-6, "head": 1e-3
    }
