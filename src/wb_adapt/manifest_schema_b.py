"""Run-manifest schema part B: training, environment, selection, test access."""

from __future__ import annotations

from typing import Any

from .manifest_schema_a import _NULLABLE_STR

PROPS_B: dict[str, Any] = {
    "training": {"type": "object", "additionalProperties": False,
                 "required": ["loss", "epochs", "physical_batch_size",
                              "gradient_accumulation", "precision"],
                 "properties": {
                     "loss": {"enum": ["unweighted_cross_entropy",
                                       "class_weighted_cross_entropy"]},
                     "class_weights": {"type": ["object", "null"]},
                     "learning_rates": {"type": ["object", "null"]},
                     "optimizer": {"const": "AdamW"},
                     "weight_decay": {"const": 0.01},
                     "epochs": {"const": 20},
                     "physical_batch_size": {"const": 16},
                     "gradient_accumulation": {"const": 2},
                     "optimizer_steps": {"type": ["integer", "null"]},
                     "final_window_size": {"type": ["integer", "null"]},
                     "gradient_clip_global_norm": {"const": 1.0},
                     "precision": {"const": "fp16_mixed"},
                     "gradient_checkpointing": {"type": ["boolean", "null"]}}},
    "environment": {"type": "object", "additionalProperties": True,
                    "required": ["python", "gpu", "cuda"],
                    "properties": {
                        "python": {"type": "string"},
                        "packages": {"type": "object"},
                        "gpu": {"type": ["string", "null"]},
                        "cuda": {"type": ["string", "null"]}}},
    "attempts": {"type": "array", "items": {"type": "object"}},
    "selection": {"type": "object", "additionalProperties": False,
                  "required": ["rule_a_epoch", "rule_b_epoch"],
                  "properties": {
                      "per_epoch_validation_file": _NULLABLE_STR,
                      "rule_a_epoch": {"type": ["integer", "null"]},
                      "rule_b_epoch": {"type": ["integer", "null"]},
                      "rule_a_checkpoint": _NULLABLE_STR,
                      "rule_b_checkpoint": _NULLABLE_STR,
                      "shared_checkpoint": {"type": ["boolean", "null"]}}},
    "artifacts": {"type": "object"},
    "quality_gates": {"type": "object"},
    "result_json": _NULLABLE_STR,
    "stdout_log": _NULLABLE_STR,
    "test_access": {"type": "object", "additionalProperties": False,
                    "required": ["permitted"],
                    "properties": {
                        "permitted": {"type": "boolean"},
                        "freeze_tag": _NULLABLE_STR}},
}
