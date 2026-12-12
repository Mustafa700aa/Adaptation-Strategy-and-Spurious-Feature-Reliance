"""Run-manifest schema part A: identity, code, dataset, model, seeds.

Mandatory fields per Phase 3 Section 11.2. Later-stage fields are
nullable now; any breaking change requires a schema-version bump plus a
dated protocol note.
"""

from __future__ import annotations

from typing import Any

MANIFEST_SCHEMA_VERSION = "1.0"
_NULLABLE_STR = {"oneOf": [{"type": "string"}, {"type": "null"}]}
_HEX64 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}

REQUIRED_FIELDS = [
    "schema_version", "run_id", "config_sha256", "block", "status",
    "code", "dataset", "model", "seeds", "training", "environment",
    "attempts", "selection", "artifacts", "quality_gates", "test_access",
]

PROPS_A: dict[str, Any] = {
    "schema_version": {"const": MANIFEST_SCHEMA_VERSION},
    "run_id": {"type": "string", "minLength": 1},
    "config_sha256": {"oneOf": [_HEX64, {"type": "null"}]},
    "block": {"enum": ["tuning", "core", "sensitivity"]},
    "run_type": {"enum": ["encoder_training", "lp_fit"]},
    "arm": {"enum": ["lp", "lora_4", "lora_16", "lora_64", "full_ft"]},
    "level_pct": {"enum": [100, 25, 10, 5]},
    "loss": {"enum": ["erm", "class_weighted"]},
    "status": {"enum": ["planned", "queued", "running", "resumable",
                        "succeeded", "failed"]},
    "code": {"type": "object", "additionalProperties": False,
             "required": ["git_commit", "git_dirty"],
             "properties": {
                 "git_commit": _NULLABLE_STR,
                 "git_dirty": {"type": "boolean"},
                 "package_version": {"type": "string"}}},
    "dataset": {"type": "object", "additionalProperties": False,
                "required": ["repository", "revision", "parquet_sha256",
                             "subset_manifest_sha256"],
                "properties": {
                    "repository": {"const": "grodino/waterbirds"},
                    "revision": {"const": "e9856c710d0da2e4029d116cdd9d5fce7cc2bc80"},
                    "parquet_sha256": {"type": "object"},
                    "subset_manifest": _NULLABLE_STR,
                    "subset_manifest_sha256": {"oneOf": [_HEX64,
                                                        {"type": "null"}]},
                    "group_counts": {"type": "object"}}},
    "model": {"type": "object", "additionalProperties": False,
              "required": ["model_id", "revision", "arm",
                           "trainable_parameter_count"],
              "properties": {
                  "model_id": {"const": "openai/clip-vit-base-patch16"},
                  "revision": {"const": "2182e92bc6c938baab784752302f13a1832b5c70"},
                  "arm": {"enum": ["lp", "lora_4", "lora_16", "lora_64",
                                   "full_ft"]},
                  "trainable_parameter_count": {"type": "integer",
                                                "minimum": 0},
                  "initial_head_sha256": _NULLABLE_STR,
                  "lora": {"oneOf": [
                      {"type": "object", "additionalProperties": False,
                       "required": ["rank", "alpha", "dropout", "use_rslora",
                                    "target_modules",
                                    "vision_blocks_adapted"],
                       "properties": {
                           "rank": {"enum": [4, 16, 64]},
                           "alpha": {"enum": [4, 16, 64]},
                           "dropout": {"const": 0.05},
                           "use_rslora": {"const": False},
                           "target_modules": {"const": ["q_proj", "k_proj"]},
                           "vision_blocks_adapted": {"const": 12}}},
                      {"type": "null"}]}}},
    "seeds": {"type": "object", "additionalProperties": False,
              "required": ["subset", "training"],
              "properties": {
                  "subset": {"type": ["integer", "null"]},
                  "training": {"type": ["integer", "null"]},
                  "tuning": {"type": ["integer", "null"]},
                  "dfr_cv": {"type": ["integer", "null"]},
                  "dfr_fits": {"type": ["array", "null"]}}},
}
