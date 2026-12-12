"""Per-file configuration validators: exact-key checking and type checks.

Unknown or missing keys are errors, never warnings. Deep scientific
values are cross-checked against constants in ``protocol_check``.
This module is self-contained (no imports from ``config``) to avoid a
circular import; ``config`` re-exports the shared helpers.
"""

from __future__ import annotations

from typing import Any


class ConfigError(Exception):
    """Raised for any invalid, missing, or unknown configuration content."""


def require_keys(data: dict, expected: set[str], ctx: str) -> None:
    got = set(data.keys())
    missing = sorted(expected - got)
    unknown = sorted(got - expected)
    if missing:
        raise ConfigError(f"{ctx}: missing keys {missing}")
    if unknown:
        raise ConfigError(f"{ctx}: unknown keys {unknown}")


def _expect_types(data: dict, spec: dict[str, type], ctx: str) -> None:
    for key, typ in spec.items():
        if key not in data:
            continue
        value = data[key]
        ok = isinstance(value, typ) and not (typ is int and isinstance(value, bool))
        if not ok:
            raise ConfigError(f"{ctx}: key {key!r} must be {typ.__name__}")


_PROTOCOL_KEYS = {
    "schema_version", "title", "arms", "trainable_arms",
    "scarcity_levels_pct", "core_scarcity_levels_pct",
    "sensitivity_scarcity_levels_pct", "replicates", "subset_seeds",
    "training_seeds", "tuning_seeds", "validation_split_seed",
    "dfr_cv_seed", "dfr_fit_seeds", "primary_training_objective",
    "sensitivity_training_objective", "class_weight_formula",
    "minority_group_levels", "majority_group_counts", "tdwa_weights",
    "checkpoint_selection_rules", "primary_selection_rule",
    "minimum_effect_delta_pp", "bootstrap_resamples", "dfr",
    "workload_accounting",
}
_DATASET_KEYS = {
    "schema_version", "repository", "revision", "parquet_sha256",
    "split_totals", "group_counts", "validation_partition",
    "preprocessing", "provenance", "redistribution",
}
_MODEL_KEYS = {
    "schema_version", "model_id", "revision", "vision_encoder",
    "num_vision_blocks", "feature_dim", "embedding", "text_tower",
    "classifier", "lora", "parameter_policy",
}
_TRAINING_KEYS = {
    "schema_version", "loss", "sensitivity_loss", "optimizer", "weight_decay",
    "weight_decay_exclusions", "epochs", "early_stopping",
    "physical_batch_size", "gradient_accumulation", "effective_batch_size",
    "final_window_normalization", "scheduler", "gradient_clip_global_norm",
    "precision", "augmentation", "batch_ordering", "checkpoint_policy",
    "resume_policy",
}
_LR_KEYS = {"schema_version", "tuning", "candidates"}
_LR_TUNING_KEYS = {
    "condition", "tuning_seeds", "epochs", "evaluation",
    "best_epoch_score", "candidate_score", "tie_break", "freeze",
    "retune_at_reduced_levels", "test_data_in_tuning",
}
_LR_CANDIDATE_KEYS = {"lp", "lora_4", "lora_16", "lora_64", "full_ft"}
_ARM_KEYS = {
    "schema_version", "arm_id", "trainable_components",
    "frozen_components", "implementation", "run_type", "lora",
}
# full_ft additionally records the gradient-checkpointing policy.
_ARM_KEYS_FULL_FT = _ARM_KEYS | {"gradient_checkpointing"}

_LORA_KEYS = {
    "rank", "alpha", "dropout", "use_rslora", "target_modules",
    "target_scope", "init",
}
_PATH_KEYS = {
    "schema_version", "profile", "work_root", "artifact_root",
    "dataset_cache", "ledger_path", "artifact_subdirs",
}
_PATH_KEYS_COLAB = _PATH_KEYS | {"storage_policy"}
_CONTRASTS_KEYS = {
    "schema_version", "minimum_effect_delta_pp", "primary_selection_rule",
    "families", "H1a", "H1b", "H2a", "H2b", "H3", "H4", "decision_rules",
}
_BOOTSTRAP_KEYS = {
    "schema_version", "method", "resamples", "rng_seed", "outer_stage",
    "inner_stage", "recompute_per_resample", "multiplicity",
    "interpretation_limits",
}


def validate_protocol(data: dict) -> None:
    require_keys(data, _PROTOCOL_KEYS, "protocol.yaml")
    _expect_types(
        data,
        {"schema_version": str, "replicates": int,
         "validation_split_seed": int, "dfr_cv_seed": int,
         "minimum_effect_delta_pp": float, "bootstrap_resamples": int},
        "protocol.yaml",
    )
    for list_key in ("arms", "trainable_arms", "scarcity_levels_pct",
                     "core_scarcity_levels_pct", "sensitivity_scarcity_levels_pct",
                     "subset_seeds", "training_seeds", "tuning_seeds",
                     "dfr_fit_seeds", "checkpoint_selection_rules"):
        if not isinstance(data[list_key], list):
            raise ConfigError(f"protocol.yaml: {list_key} must be a list")
    if not isinstance(data["minority_group_levels"], dict) or not isinstance(
        data["tdwa_weights"], dict
    ) or not isinstance(data["workload_accounting"], dict) or not isinstance(data["dfr"], dict):
        raise ConfigError("protocol.yaml: minority_group_levels, tdwa_weights, "
                          "workload_accounting, and dfr must be mappings")


def validate_dataset(data: dict) -> None:
    require_keys(data, _DATASET_KEYS, "dataset.yaml")


def validate_model(data: dict) -> None:
    require_keys(data, _MODEL_KEYS, "model.yaml")


def validate_training(data: dict) -> None:
    require_keys(data, _TRAINING_KEYS, "training.yaml")


def validate_learning_rates(data: dict) -> None:
    require_keys(data, _LR_KEYS, "learning_rates.yaml")
    require_keys(data["tuning"], _LR_TUNING_KEYS, "learning_rates.yaml:tuning")
    require_keys(data["candidates"], _LR_CANDIDATE_KEYS,
                 "learning_rates.yaml:candidates")


def validate_arm(arm: str, data: dict) -> None:
    expected = _ARM_KEYS_FULL_FT if arm == "full_ft" else _ARM_KEYS
    require_keys(data, expected, f"arms/{arm}.yaml")
    if data["arm_id"] != arm:
        raise ConfigError(f"arms/{arm}.yaml: arm_id must be {arm!r}")
    if arm.startswith("lora_"):
        if not isinstance(data["lora"], dict):
            raise ConfigError(f"arms/{arm}.yaml: lora must be a mapping")
        require_keys(data["lora"], _LORA_KEYS, f"arms/{arm}.yaml:lora")
    else:
        if data["lora"] is not None:
            raise ConfigError(f"arms/{arm}.yaml: lora must be null for non-LoRA arm")


def validate_paths(data: dict, profile: str) -> None:
    expected = _PATH_KEYS_COLAB if profile == "colab" else _PATH_KEYS
    require_keys(data, expected, f"paths.{profile}.yaml")
    if data["profile"] != profile:
        raise ConfigError(f"paths.{profile}.yaml: profile must be {profile!r}")
    if profile == "colab":
        require_keys(
            data["storage_policy"],
            {"active_training_on_local_disk", "persistence",
             "fuse_atomicity_assumed"},
            "paths.colab.yaml:storage_policy",
        )


def validate_contrasts(data: dict) -> None:
    require_keys(data, _CONTRASTS_KEYS, "analysis/contrasts.yaml")


def validate_bootstrap(data: dict) -> None:
    require_keys(data, _BOOTSTRAP_KEYS, "analysis/bootstrap.yaml")
