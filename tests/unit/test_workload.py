"""Tests for run identity and workload materialization."""

from __future__ import annotations

import pytest

from wb_adapt import constants
from wb_adapt.identifiers import build_run_id, format_level, parse_run_id
from wb_adapt.workload import RunAccountingError, materialize_all_runs, run_accounting


def test_format_level():
    assert format_level(100) == "100"
    assert format_level(5) == "005"
    with pytest.raises(ValueError):
        format_level(-1)


def test_run_id_build_and_parse_roundtrip():
    run_id = build_run_id(
        block="core", arm="lora_16", level_pct=5, run_type="encoder_training",
        replicate=3, loss="erm")
    assert run_id == "core__lora_16__level_005__replicate_3__erm"
    parsed = parse_run_id(run_id)
    assert parsed["block"] == "core" and parsed["arm"] == "lora_16"
    assert parsed["level_pct"] == 5 and parsed["replicate"] == 3
    assert parsed["loss"] == "erm"
    assert parsed["run_type"] == "encoder_training"


def test_tuning_run_id_contains_candidate_and_seed():
    run_id = build_run_id(
        block="tuning", arm="lora_4", level_pct=100, run_type="encoder_training",
        tuning_seed=4701, lr_candidate=5.0e-5, loss="erm")
    assert "tuning_seed_4701" in run_id and "lr_5.0e-05" in run_id
    parsed = parse_run_id(run_id)
    assert parsed["tuning_seed"] == 4701
    assert parsed["lr_candidate"] == 5.0e-5


def test_materialized_accounting_matches_locked(all_runs):
    counts = run_accounting(all_runs)
    for field, value in constants.WORKLOAD_ACCOUNTING.items():
        assert counts[field] == value, field
    assert counts["total_runs"] == 174


def test_materialization_is_deterministic(cfg, all_runs):
    again = materialize_all_runs(cfg.protocol)
    assert [d.run_id for d in again] == [d.run_id for d in all_runs]


def test_all_run_ids_unique(all_runs):
    ids = [d.run_id for d in all_runs]
    assert len(ids) == len(set(ids))


def test_core_covers_all_levels_and_replicates(all_runs):
    core = [d for d in all_runs if d.block == "core"]
    levels = {d.level_pct for d in core}
    assert levels == {100, 25, 10, 5}
    assert all(d.replicate in range(1, 6) for d in core)
    assert all(d.loss == "erm" for d in core)


def test_sensitivity_only_endpoints_and_weighted(all_runs):
    sens = [d for d in all_runs if d.block == "sensitivity"]
    assert {d.level_pct for d in sens} == {100, 5}
    assert all(d.loss == "class_weighted" for d in sens)


def test_replicate_seed_mapping(all_runs):
    core = next(d for d in all_runs
                if d.block == "core" and d.arm == "lp" and d.replicate == 2
                and d.level_pct == 100)
    assert core.subset_seed == 1702 and core.training_seed == 2702


def test_accounting_mismatch_detected(all_runs):
    with pytest.raises(RunAccountingError):
        from wb_adapt.workload import verify_run_accounting
        verify_run_accounting(all_runs[:-1])
