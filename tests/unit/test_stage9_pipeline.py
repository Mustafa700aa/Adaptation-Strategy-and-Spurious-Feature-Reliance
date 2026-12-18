"""Unit tests for Stage 9: protocol freeze, sealed test eval, hierarchical bootstrap, and report."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from wb_adapt.analysis.bootstrap import classify_interval_vs_delta, run_hierarchical_bootstrap
from wb_adapt.analysis.report import run_analysis
from wb_adapt.config import load_configs
from wb_adapt.experiments.release import ReleaseError, create_protocol_freeze
from wb_adapt.experiments.test_eval import run_test_evaluation
from wb_adapt.storage.atomic import atomic_write_json, sha256_file
from wb_adapt.storage.execution_ledger import ExecutionLedger
from wb_adapt.workload import materialize_all_runs


def test_classify_interval_vs_delta():
    assert classify_interval_vs_delta(0.06, 0.12) == "consistent_with_exceeding_benchmark_not_confirmation"
    assert classify_interval_vs_delta(-0.02, 0.04) == "benchmark_not_supported_not_proof_of_zero"
    assert classify_interval_vs_delta(0.01, 0.08) == "unresolved_relative_to_benchmark"


def test_hierarchical_bootstrap_determinism_and_contrasts():
    rng = np.random.Generator(np.random.PCG64(101))
    groups = np.array(["0,0"] * 20 + ["0,1"] * 20 + ["1,0"] * 20 + ["1,1"] * 20)
    y = np.array([int(g.split(",")[0]) for g in groups])
    a = np.array([int(g.split(",")[1]) for g in groups])

    preds = {}
    for blk, levels in (("core", (100, 25, 10, 5)), ("sensitivity", (100, 5))):
        for arm in ("lp", "lora_4", "lora_16", "lora_64", "full_ft"):
            for lvl in levels:
                for rep in range(1, 6):
                    # Construct synthetic predictions with realistic DFR boost on lora_16 at 5%.
                    head_b = y.copy()
                    dfr_b = y.copy()
                    if arm == "full_ft" and lvl == 5:
                        head_b[40:50] = 1 - y[40:50]
                        dfr_b[40:48] = 1 - y[40:48]
                    elif arm == "lora_16" and lvl == 5:
                        head_b[40:46] = 1 - y[40:46]
                        # DFR recovers all errors -> positive H1a & H1b!
                    preds[(blk, arm, lvl, rep)] = {
                        "groups": groups,
                        "y": y,
                        "a": a,
                        "pred_rule_a": head_b,
                        "pred_rule_b": head_b,
                        "dfr_pred_rule_a": dfr_b,
                        "dfr_pred_rule_b": dfr_b,
                        "sdfr_pred_rule_b": a.copy(),
                    }

    b1 = run_hierarchical_bootstrap(preds, resamples=200, rng_seed=20261212, ceiling_triggered=False)
    b2 = run_hierarchical_bootstrap(preds, resamples=200, rng_seed=20261212, ceiling_triggered=False)
    assert b1["contrasts"]["H1a"]["ci_low_pp"] == b2["contrasts"]["H1a"]["ci_low_pp"]
    assert b1["contrasts"]["H1a"]["mean_pp"] > 30.0
    assert len(b1["contrasts"]["H1b"]) == 5
    assert "H2a" in b1["contrasts"] and "H2b" in b1["contrasts"]
    assert len(b1["contrasts"]["H3"]) == 3
    assert len(b1["contrasts"]["H4"]) == 6


def _init_clean_git_repo(repo_dir: Path) -> None:
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


def test_stage9_full_pipeline_synthetic(tmp_path, repo_root):
    syn_repo = tmp_path / "repo"
    shutil.copytree(
        repo_root, syn_repo,
        ignore=shutil.ignore_patterns(
            "runs", "artifacts_local", ".git", "__pycache__", "predictions", "release"
        ),
    )
    (syn_repo / "predictions").mkdir(exist_ok=True)
    (syn_repo / "release").mkdir(exist_ok=True)
    work_root = tmp_path / "work"
    art_root = tmp_path / "artifacts"
    cache_root = tmp_path / "cache"
    raw_dir = cache_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = syn_repo / "runs" / "execution_ledger.json"

    paths_yaml = (
        'schema_version: "1.0"\n'
        "profile: local\n"
        f"work_root: {work_root.as_posix()}\n"
        f"artifact_root: {art_root.as_posix()}\n"
        f"dataset_cache: {cache_root.as_posix()}\n"
        f"ledger_path: {ledger_path.as_posix()}\n"
        "artifact_subdirs:\n"
        "  data: data\n  features: features\n  checkpoints: checkpoints\n"
        "  runs: runs\n  predictions: predictions\n  diagnostics: diagnostics\n"
        "  logs: logs\n  analysis: analysis\n  release: release\n"
    )
    (syn_repo / "configs" / "paths.local.yaml").write_text(paths_yaml, encoding="utf-8")

    # Build a synthetic test parquet matching exact group proportions (4 rows each -> total 16).
    images, ys, aas = [], [], []
    for y in (0, 1):
        for a in (0, 1):
            for i in range(4):
                arr = np.full((32, 32, 3), 40 + 100 * y + 20 * a, dtype=np.uint8)
                buf = io.BytesIO()
                Image.fromarray(arr).save(buf, format="PNG")
                images.append(buf.getvalue())
                ys.append(y)
                aas.append(a)
    test_pq = raw_dir / "test-00000-of-00001.parquet"
    pq.write_table(pa.table({"image": images, "label": ys, "place": aas}), test_pq)
    test_sha = sha256_file(test_pq)

    exp_path = syn_repo / "data_manifest" / "expected_dataset.json"
    exp = json.loads(exp_path.read_text(encoding="utf-8"))
    exp["parquet_sha256"][test_pq.name] = test_sha
    exp["groups"]["test"] = {"0,0": 4, "0,1": 4, "1,0": 4, "1,1": 4, "total": 16}
    exp_path.write_text(json.dumps(exp), encoding="utf-8")

    cfg = load_configs(syn_repo, "local")
    defs = materialize_all_runs(cfg.protocol)
    ledger = ExecutionLedger.create(ledger_path, defs)

    _init_clean_git_repo(syn_repo)

    # Incomplete ledger must fail protocol freeze.
    with pytest.raises(ReleaseError, match="ledger incomplete"):
        create_protocol_freeze(syn_repo, cfg)

    # Mark all 174 runs succeeded with minimal artifacts + Stage 7 diagnostics.
    dummy_head = {
        "target": "class",
        "selected_c": 1.0,
        "fit_seeds": [3701],
        "scaler_mean": [0.0] * 512,
        "scaler_scale": [1.0] * 512,
        "coef": [1.0] + [0.0] * 511,
        "intercept": [-0.5],
        "report": {},
        "cv_log": [],
    }
    atomic_write_json(
        work_root / "diagnostics" / "lp_frozen_reference.json",
        {"dfr_head": dummy_head, "sdfr_head": dummy_head},
    )

    for d in defs:
        ledger.transition(d.run_id, "queued")
        ledger.transition(d.run_id, "running")
        if d.block in ("core", "sensitivity"):
            ckpt_dir = work_root / "runs" / d.run_id / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            if d.run_type == "lp_fit":
                ckpt_p = ckpt_dir / "best_shared_ep01.npz"
                W = np.zeros((512, 2), dtype=np.float64)
                W[0, 1] = 1.0
                np.savez(ckpt_p, W=W, b=np.array([0.5, 0.0]))
            else:
                ckpt_p = ckpt_dir / "best_shared_ep01.pt"
                ckpt_p.write_bytes(b"ckpt")
                atomic_write_json(
                    work_root / "diagnostics" / f"{d.run_id}__diagnostics.json",
                    {
                        "run_id": d.run_id,
                        "block": d.block,
                        "arm": d.arm,
                        "level_pct": d.level_pct,
                        "replicate": d.replicate,
                        "dfr_rule_a": dummy_head,
                        "dfr_rule_b": dummy_head,
                        "sdfr_rule_b": dummy_head,
                        "drift_rule_b": {"overall": 0.01, "per_group": {"0,0": 0.01, "0,1": 0.01, "1,0": 0.01, "1,1": 0.01}},
                    },
                )
            atomic_write_json(
                work_root / "runs" / d.run_id / "manifest.json",
                {
                    "run_id": d.run_id,
                    "selection": {
                        "rule_a_epoch": 1,
                        "rule_b_epoch": 1,
                        "rule_a_checkpoint": str(ckpt_p),
                        "rule_b_checkpoint": str(ckpt_p),
                        "shared_checkpoint": True,
                    },
                },
            )
        ledger.mark_success(
            d.run_id,
            evidence={
                "result_schema_valid": True,
                "required_artifacts_verified": True,
                "commit_marker_ids": ["m1"],
                "quality_gates_passed": True,
            },
        )

    rel = create_protocol_freeze(syn_repo, cfg, freeze_tag="freeze-test-v1")
    assert rel["record"]["clean_tree"] is True
    assert rel["record"]["ledger_complete"] is True
    assert (syn_repo / "release" / "protocol_freeze.json").is_file()

    # Run sealed test evaluation on synthetic 16-image test split.
    def fake_frozen(imgs):
        feats = np.zeros((len(imgs), 512), dtype=np.float32)
        feats[:, 0] = np.array(ys, dtype=np.float32)
        return feats

    def fake_eval_ckpt(**_kw):
        return np.array(ys, dtype=int), fake_frozen(np.zeros((len(ys), 1)))

    te = run_test_evaluation(
        syn_repo, cfg, extract_frozen_fn=fake_frozen, eval_ckpt_fn=fake_eval_ckpt
    )
    assert te["test_count"] == 16
    assert te["evaluated_runs"] == 150  # 100 core + 50 sensitivity
    assert (syn_repo / "release" / "artifact_checksums.json").is_file()

    # Run Stage 9 hierarchical bootstrap & final reporting.
    an = run_analysis(syn_repo, cfg, resamples=100)
    assert Path(an["report_path"]).is_file()
    assert Path(an["summary_path"]).is_file()
    assert (syn_repo / "analysis" / "tables" / "contrasts_summary.csv").is_file()
