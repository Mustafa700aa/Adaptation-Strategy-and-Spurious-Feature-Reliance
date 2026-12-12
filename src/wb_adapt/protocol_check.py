"""Cross-validation of loaded configuration against the locked constants.

Every disagreement raises ProtocolViolationError: the finalized Phase 1-3
documents are authoritative; a mismatch is a protocol deviation requiring
explicit approval and a dated protocol note, never a silent update.
"""

from __future__ import annotations

from typing import Any

from . import constants
from .config import AllConfigs, ProtocolViolationError

LOCK = constants.PROTOCOL_LOCKED


def _eq(path: str, got: Any, want: Any) -> None:
    if got != want:
        raise ProtocolViolationError(
            f"protocol deviation at {path}: configured {got!r} != locked {want!r}"
        )


def _check_protocol(p: dict) -> None:
    for key in ("arms", "trainable_arms", "scarcity_levels_pct",
                "sensitivity_scarcity_levels_pct", "subset_seeds",
                "training_seeds", "tuning_seeds", "dfr_fit_seeds",
                "checkpoint_selection_rules"):
        _eq(f"protocol.{key}", list(p[key]), LOCK[key])
    for key in ("replicates", "validation_split_seed", "dfr_cv_seed",
                "minimum_effect_delta_pp", "bootstrap_resamples",
                "primary_selection_rule", "primary_training_objective",
                "sensitivity_training_objective"):
        _eq(f"protocol.{key}", p[key], LOCK[key])
    _eq("protocol.minority_group_levels",
        {int(k): v for k, v in p["minority_group_levels"].items()},
        LOCK["minority_group_levels"])
    _eq("protocol.majority_group_counts", p["majority_group_counts"],
        LOCK["majority_group_counts"])
    _eq("protocol.tdwa_weights", p["tdwa_weights"], LOCK["tdwa_weights"])
    _eq("protocol.workload_accounting", p["workload_accounting"],
        constants.WORKLOAD_ACCOUNTING)
    for key in ("cv_folds", "final_fits", "balanced_per_group", "c_candidates"):
        _eq(f"protocol.dfr.{key}", p["dfr"][key], constants.DFR_LOCKED[key])


def _check_dataset(d: dict) -> None:
    for key in ("repository", "revision", "parquet_sha256", "split_totals"):
        _eq(f"dataset.{key}", d[key], constants.DATASET_LOCKED[key])
    _eq("dataset.group_counts",
        {s: {str(k): v for k, v in g.items()} for s, g in d["group_counts"].items()},
        constants.DATASET_LOCKED["group_counts"])
    part = d["validation_partition"]
    locked_part = constants.DATASET_LOCKED["validation_partition"]
    _eq("dataset.validation_partition.seed", part["seed"], locked_part["seed"])
    for half, locked_total in (("selection_half", 601), ("dfr_half", 598)):
        got = {str(k): v for k, v in part[half].items() if k != "total"}
        want = {k: v for k, v in locked_part[half].items() if k != "total"}
        _eq(f"dataset.validation_partition.{half}", got, want)
        total = part[half].get("total", sum(got.values()))
        _eq(f"dataset.validation_partition.{half}.total", total, locked_total)


def _check_model(m: dict) -> None:
    for key in ("model_id", "revision", "num_vision_blocks", "feature_dim"):
        _eq(f"model.{key}", m[key], constants.MODEL_LOCKED[key])
    for key, want in constants.MODEL_LOCKED["classifier"].items():
        _eq(f"model.classifier.{key}", m["classifier"].get(key), want)
    for key in ("target_modules", "dropout", "use_rslora", "alpha_rule"):
        _eq(f"model.lora.{key}", m["lora"][key], constants.MODEL_LOCKED["lora"][key])


def _check_training(t: dict) -> None:
    for key in ("loss", "sensitivity_loss", "optimizer", "weight_decay",
                "epochs", "physical_batch_size", "gradient_accumulation",
                "effective_batch_size", "gradient_clip_global_norm",
                "precision", "augmentation"):
        _eq(f"training.{key}", t[key], constants.TRAINING_LOCKED[key])
    _eq("training.scheduler.warmup_fraction",
        t["scheduler"]["warmup_fraction"], constants.TRAINING_LOCKED["warmup_fraction"])
    _eq("training.scheduler.decay", t["scheduler"]["decay"],
        constants.TRAINING_LOCKED["decay"])
    _eq("training.early_stopping", t["early_stopping"], False)


def _check_learning_rates(lr: dict) -> None:
    c = lr["candidates"]
    for arm in LOCK["arms"]:
        want = constants.LR_CANDIDATES_LOCKED[arm]
        for param, locked in want.items():
            got = c[arm][param]
            _eq(f"learning_rates.candidates.{arm}.{param}", got, locked)
    _eq("learning_rates.tuning.test_data_in_tuning",
        lr["tuning"]["test_data_in_tuning"], "never")
    _eq("learning_rates.tuning.retune_at_reduced_levels",
        lr["tuning"]["retune_at_reduced_levels"], False)


def _check_arms(arms: dict) -> None:
    for arm, data in arms.items():
        if arm.startswith("lora_"):
            rank = int(arm.removeprefix("lora_"))
            lora = data["lora"]
            _eq(f"arms.{arm}.lora.rank", lora["rank"], rank)
            _eq(f"arms.{arm}.lora.alpha", lora["alpha"], rank)
            _eq(f"arms.{arm}.lora.dropout", lora["dropout"], 0.05)
            _eq(f"arms.{arm}.lora.use_rslora", lora["use_rslora"], False)
            _eq(f"arms.{arm}.lora.target_modules", lora["target_modules"],
                ["q_proj", "k_proj"])
        elif data["lora"] is not None:
            _eq(f"arms.{arm}.lora", data["lora"], None)


def _check_analysis(cfg: AllConfigs) -> None:
    _eq("contrasts.minimum_effect_delta_pp",
        cfg.contrasts["minimum_effect_delta_pp"], LOCK["minimum_effect_delta_pp"])
    _eq("contrasts.primary_selection_rule",
        cfg.contrasts["primary_selection_rule"], LOCK["primary_selection_rule"])
    _eq("bootstrap.resamples", cfg.bootstrap["resamples"], LOCK["bootstrap_resamples"])
    _eq("bootstrap.rng_seed", cfg.bootstrap["rng_seed"], constants.BOOTSTRAP_RNG_SEED)


def validate_all_against_constants(cfg: AllConfigs) -> None:
    """Validate every locked field; raise ProtocolViolationError on any drift."""
    _check_protocol(cfg.protocol)
    _check_dataset(cfg.dataset)
    _check_model(cfg.model)
    _check_training(cfg.training)
    _check_learning_rates(cfg.learning_rates)
    _check_arms(cfg.arms)
    _check_analysis(cfg)
