"""Tests for the run-manifest and release-record schemas."""

from __future__ import annotations

import copy

import jsonschema
import pytest

from wb_adapt.schemas import validate_manifest, validate_release_record


def valid_manifest():
    return {
        "schema_version": "1.0",
        "run_id": "core__lora_16__level_005__replicate_1__erm",
        "config_sha256": "1" * 64,
        "block": "core",
        "run_type": "encoder_training",
        "arm": "lora_16",
        "level_pct": 5,
        "loss": "erm",
        "status": "succeeded",
        "code": {"git_commit": "0" * 40, "git_dirty": False,
                 "package_version": "0.1.0"},
        "dataset": {
            "repository": "grodino/waterbirds",
            "revision": "e9856c710d0da2e4029d116cdd9d5fce7cc2bc80",
            "parquet_sha256": {"train": "a" * 64},
            "subset_manifest": "subsets/replicate_1.json",
            "subset_manifest_sha256": "2" * 64,
            "group_counts": {"0,0": 3498},
        },
        "model": {
            "model_id": "openai/clip-vit-base-patch16",
            "revision": "2182e92bc6c938baab784752302f13a1832b5c70",
            "arm": "lora_16",
            "trainable_parameter_count": 12345,
            "initial_head_sha256": "3" * 64,
            "lora": {"rank": 16, "alpha": 16, "dropout": 0.05,
                     "use_rslora": False,
                     "target_modules": ["q_proj", "k_proj"],
                     "vision_blocks_adapted": 12},
        },
        "seeds": {"subset": 1701, "training": 2701, "tuning": None,
                  "dfr_cv": None, "dfr_fits": None},
        "training": {
            "loss": "unweighted_cross_entropy",
            "class_weights": None,
            "learning_rates": {"adapter": 5e-5, "head": 1e-3},
            "optimizer": "AdamW",
            "weight_decay": 0.01,
            "epochs": 20,
            "physical_batch_size": 16,
            "gradient_accumulation": 2,
            "optimizer_steps": 2900,
            "final_window_size": 16,
            "gradient_clip_global_norm": 1.0,
            "precision": "fp16_mixed",
            "gradient_checkpointing": False,
        },
        "environment": {"python": "3.12.10", "gpu": "Tesla T4",
                        "cuda": "12.2", "packages": {}},
        "attempts": [{"attempt": 1, "outcome": "succeeded"}],
        "selection": {
            "per_epoch_validation_file": "runs/x/epochs.json",
            "rule_a_epoch": 12, "rule_b_epoch": 17,
            "rule_a_checkpoint": "a.pt", "rule_b_checkpoint": "b.pt",
            "shared_checkpoint": False,
        },
        "artifacts": {"result_json": "results/x.json"},
        "quality_gates": {"all": True},
        "result_json": "results/x.json",
        "stdout_log": "logs/x.log",
        "test_access": {"permitted": False, "freeze_tag": None},
    }


def test_valid_manifest_passes():
    validate_manifest(valid_manifest())


def test_null_config_hash_allowed_pre_freeze():
    m = valid_manifest()
    m["config_sha256"] = None
    validate_manifest(m)


@pytest.mark.parametrize("key", [
    "run_id", "config_sha256", "block", "status", "code", "dataset",
    "model", "seeds", "training", "environment", "attempts", "selection",
    "artifacts", "quality_gates", "test_access",
])
def test_missing_required_field_rejected(key):
    m = valid_manifest()
    del m[key]
    with pytest.raises(jsonschema.ValidationError):
        validate_manifest(m)


def test_wrong_dataset_revision_rejected():
    m = valid_manifest()
    m["dataset"]["revision"] = "tampered"
    with pytest.raises(jsonschema.ValidationError):
        validate_manifest(m)


def test_lora_null_required_for_non_lora_arm():
    m = valid_manifest()
    m["model"]["arm"] = "full_ft"
    m["model"]["lora"] = None
    validate_manifest(m)
    m2 = valid_manifest()
    m2["model"]["lora"]["rank"] = 8  # not an approved rank
    with pytest.raises(jsonschema.ValidationError):
        validate_manifest(m2)


def test_test_access_permitted_false_pre_freeze():
    m = valid_manifest()
    assert m["test_access"]["permitted"] is False


def valid_release_record():
    return {
        "schema_version": "1.0",
        "freeze_tag": "protocol-freeze-v1",
        "freeze_commit": "0" * 40,
        "clean_tree": True,
        "ledger_complete": True,
        "analysis_script_sha256": "1" * 64,
        "config_hash": "2" * 64,
        "workload_accounting": {"total_encoder_runs": 136,
                                "total_lp_fits": 38},
    }


def test_valid_release_record_passes():
    validate_release_record(valid_release_record())


@pytest.mark.parametrize("patch,error", [
    ({"clean_tree": False}, True),
    ({"ledger_complete": False}, True),
    ({"workload_accounting": {"total_encoder_runs": 100,
                               "total_lp_fits": 38}}, True),
    ({"freeze_tag": ""}, True),
])
def test_invalid_release_records_rejected(patch, error):
    record = valid_release_record()
    record.update(patch)
    with pytest.raises(jsonschema.ValidationError):
        validate_release_record(record)
