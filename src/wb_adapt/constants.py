"""Locked scientific constants (mirror of configs/protocol.yaml).

The single source of truth is the finalized Phase 1-3 design documents.
configs/protocol.yaml encodes the same values for execution; this module
encodes them for drift detection. ``config.validate_against_constants``
refuses to load a configuration that disagrees with this module: a
mismatch is a protocol deviation, never a silent update.
"""

PROTOCOL_LOCKED = {
    "title": (
        "Adaptation Under Minority-Group Reduction: A Controlled Study of "
        "Representation Recoverability and Classifier Robustness in "
        "CLIP ViT-B/16"
    ),
    "arms": ["lp", "lora_4", "lora_16", "lora_64", "full_ft"],
    "trainable_arms": ["lora_4", "lora_16", "lora_64", "full_ft"],
    "scarcity_levels_pct": [100, 25, 10, 5],
    "sensitivity_scarcity_levels_pct": [100, 5],
    "replicates": 5,
    "subset_seeds": [1701, 1702, 1703, 1704, 1705],
    "training_seeds": [2701, 2702, 2703, 2704, 2705],
    "tuning_seeds": [4701, 4702],
    "validation_split_seed": 20261211,
    "dfr_cv_seed": 5701,
    "dfr_fit_seeds": [3701, 3702, 3703, 3704, 3705, 3706, 3707, 3708, 3709, 3710],
    "primary_training_objective": "unweighted_cross_entropy",
    "sensitivity_training_objective": "class_weighted_cross_entropy",
    "minority_group_levels": {
        100: {"landbird_on_water": 184, "waterbird_on_land": 56},
        25: {"landbird_on_water": 46, "waterbird_on_land": 14},
        10: {"landbird_on_water": 18, "waterbird_on_land": 6},
        5: {"landbird_on_water": 9, "waterbird_on_land": 3},
    },
    "majority_group_counts": {"landbird_on_land": 3498, "waterbird_on_water": 1057},
    "tdwa_weights": {
        "landbird_on_land": 0.72950991,
        "landbird_on_water": 0.03837331,
        "waterbird_on_land": 0.01167883,
        "waterbird_on_water": 0.22043796,
    },
    "checkpoint_selection_rules": ["A", "B"],
    "primary_selection_rule": "B",
    "minimum_effect_delta_pp": 5.0,
    "bootstrap_resamples": 10000,
}

DATASET_LOCKED = {
    "repository": "grodino/waterbirds",
    "revision": "e9856c710d0da2e4029d116cdd9d5fce7cc2bc80",
    "parquet_sha256": {
        "train": "575b462a17ae00e6a03b4f1833e3a5952e28492e278d3246186586c27a46367a",
        "validation": "9ab73e8625fb5856e132ecbbe509f20829e5d59a9bd087b6cda86f5c478350fb",
        "test": "fdb8696ce4db78c0ad48dd0120aaae40ce4330416d37fc41c9ea57faadc007f7",
    },
    "split_totals": {"train": 4795, "validation": 1199, "test": 5794},
    "group_counts": {
        "train": {"0,0": 3498, "0,1": 184, "1,0": 56, "1,1": 1057},
        "validation": {"0,0": 467, "0,1": 466, "1,0": 133, "1,1": 133},
        "test": {"0,0": 2255, "0,1": 2255, "1,0": 642, "1,1": 642},
    },
    "validation_partition": {
        "seed": 20261211,
        "selection_half": {"0,0": 234, "0,1": 233, "1,0": 67, "1,1": 67, "total": 601},
        "dfr_half": {"0,0": 233, "0,1": 233, "1,0": 66, "1,1": 66, "total": 598},
    },
}

MODEL_LOCKED = {
    "model_id": "openai/clip-vit-base-patch16",
    "revision": "2182e92bc6c938baab784752302f13a1832b5c70",
    "num_vision_blocks": 12,
    "feature_dim": 512,
    "classifier": {"in_features": 512, "num_classes": 2},
    "lora": {
        "target_modules": ["q_proj", "k_proj"],
        "dropout": 0.05,
        "use_rslora": False,
        "alpha_rule": "equal_to_rank",
    },
}

TRAINING_LOCKED = {
    "loss": "unweighted_cross_entropy",
    "sensitivity_loss": "class_weighted_cross_entropy",
    "class_weight_formula": "w_c = N / (2 * N_c)",
    "optimizer": "AdamW",
    "weight_decay": 0.01,
    "epochs": 20,
    "physical_batch_size": 16,
    "gradient_accumulation": 2,
    "effective_batch_size": 32,
    "warmup_fraction": 0.10,
    "decay": "cosine",
    "gradient_clip_global_norm": 1.0,
    "precision": "fp16_mixed",
    "augmentation": "none",
}

LR_CANDIDATES_LOCKED = {
    "lp": {"head": [3.0e-4, 1.0e-3, 3.0e-3, 1.0e-2]},
    "lora_4": {"adapter": [5.0e-5, 1.0e-4], "head": 1.0e-3},
    "lora_16": {"adapter": [5.0e-5, 1.0e-4], "head": 1.0e-3},
    "lora_64": {"adapter": [5.0e-5, 1.0e-4], "head": 1.0e-3},
    "full_ft": {"encoder": [5.0e-6, 1.0e-5], "head": 1.0e-3},
}

DFR_LOCKED = {
    "cv_folds": 5,
    "final_fits": 10,
    "balanced_per_group": 66,
    "penalty": "l1",
    "solver": "liblinear",
    "max_iter": 2000,
    "tol": 1.0e-4,
    "c_candidates": [1.0, 0.7, 0.3, 0.1, 0.07, 0.03, 0.01],
}

# Fixed workload accounting (Phase 3 Section 10.3). Never silently changed.
WORKLOAD_ACCOUNTING = {
    "core_encoder_runs": 80,
    "core_lp_fits": 20,
    "sensitivity_encoder_runs": 40,
    "sensitivity_lp_fits": 10,
    "tuning_encoder_runs": 16,
    "tuning_lp_fits": 8,
    "total_encoder_runs": 136,
    "total_lp_fits": 38,
}

# Bootstrap computational reproducibility seed (analysis/bootstrap.yaml).
BOOTSTRAP_RNG_SEED = 20261212
