"""Tests for configuration loading, protocol protection, and hashing."""

from __future__ import annotations

import copy

import pytest

from wb_adapt import constants
from wb_adapt.config import ConfigError, canonical_json, config_hash, load_configs
from wb_adapt.protocol_check import validate_all_against_constants
from wb_adapt.config_schemas import validate_arm


def test_load_configs_local_passes(cfg):
    assert cfg.profile == "local"
    assert cfg.protocol["replicates"] == 5


def test_config_hash_is_order_insensitive():
    a = config_hash({"x": 1, "y": [2, 3]})
    b = config_hash({"y": [2, 3], "x": 1})
    assert a == b
    assert canonical_json({"b": 2, "a": 1}) == '{"a":1,"b":2}'


TAMPERINGS = [
    ("protocol", lambda c: c.protocol["arms"].append("lora_8")),
    ("protocol", lambda c: c.protocol["subset_seeds"].__setitem__(0, 9999)),
    ("protocol", lambda c: c.protocol["tdwa_weights"].__setitem__(
        "landbird_on_land", 0.9)),
    ("protocol", lambda c: c.protocol.__setitem__("replicates", 3)),
    ("protocol", lambda c: c.protocol["minority_group_levels"].__setitem__(
        5, {"landbird_on_water": 9, "waterbird_on_land": 4})),
    ("dataset", lambda c: c.dataset.__setitem__("revision", "deadbeef")),
    ("dataset", lambda c: c.dataset["parquet_sha256"].__setitem__(
        "train", "0" * 64)),
    ("model", lambda c: c.model.__setitem__(
        "revision", "0000000000000000000000000000000000000000")),
    ("model", lambda c: c.model["lora"].__setitem__("use_rslora", True)),
    ("training", lambda c: c.training.__setitem__("epochs", 10)),
    ("training", lambda c: c.training.__setitem__("physical_batch_size", 32)),
    ("lr", lambda c: c.learning_rates["candidates"]["lp"]["head"].append(1e-4)),
    ("lr", lambda c: c.learning_rates["candidates"]["lora_16"]["adapter"]
        .__setitem__(0, 5e-4)),
    ("arms", lambda c: c.arms["lora_16"]["lora"].__setitem__("rank", 32)),
    ("arms", lambda c: c.arms["lora_4"]["lora"].__setitem__("alpha", 8)),
    ("analysis", lambda c: c.bootstrap.__setitem__("resamples", 5000)),
    ("analysis", lambda c: c.bootstrap.__setitem__("rng_seed", 1)),
    ("analysis", lambda c: c.contrasts.__setitem__(
        "minimum_effect_delta_pp", 3.0)),
]


@pytest.mark.parametrize("scope,mutate", TAMPERINGS,
                         ids=[f"{s}-{i}" for i, (s, _m) in enumerate(TAMPERINGS)])
def test_tampering_with_any_locked_value_raises(cfg, scope, mutate):
    import wb_adapt.config as config_mod
    cfg_copy = copy.deepcopy(cfg)
    mutate(cfg_copy)
    # Bypass load-time caching: validate directly against constants.
    with pytest.raises(Exception) as excinfo:
        validate_all_against_constants(cfg_copy)
    assert "protocol deviation" in str(excinfo.value)


def test_unknown_keys_rejected_in_arm_validation():
    bad = {
        "schema_version": "1.0", "arm_id": "lora_4",
        "trainable_components": ["lora_adapters", "binary_linear_head"],
        "frozen_components": ["original_clip_image_weights"],
        "implementation": "peft_standard_lora", "run_type": "encoder_training",
        "lora": {"rank": 4, "alpha": 4, "dropout": 0.05,
                 "use_rslora": False, "target_modules": ["q_proj", "k_proj"],
                 "target_scope": "x", "init": "y"},
        "rogue_key": True,
    }
    with pytest.raises(ConfigError):
        validate_arm("lora_4", bad)


def test_arm_id_mismatch_rejected():
    good = {
        "schema_version": "1.0", "arm_id": "lora_4",
        "trainable_components": ["lora_adapters"],
        "frozen_components": ["original_clip_image_weights"],
        "implementation": "peft_standard_lora", "run_type": "encoder_training",
        "lora": {"rank": 4, "alpha": 4, "dropout": 0.05,
                 "use_rslora": False, "target_modules": ["q_proj", "k_proj"],
                 "target_scope": "all", "init": "default"},
    }
    with pytest.raises(ConfigError):
        validate_arm("lora_16", good)


def test_unknown_profile_rejected(repo_root):
    with pytest.raises(ConfigError):
        load_configs(repo_root, "kaggle")


def test_constants_mirror_workload_accounting():
    assert constants.WORKLOAD_ACCOUNTING["total_encoder_runs"] == 136
    assert constants.WORKLOAD_ACCOUNTING["total_lp_fits"] == 38
