"""Training package (Stage 4): LP, encoder arms, checkpointing, resume."""

from .checkpointing import CheckpointTracker, build_run_manifest
from .engine import (
    TrainingEngineError,
    create_warmup_cosine_lambda,
    execute_encoder_run,
    execute_lp_run,
    run_config_hash,
    run_training_selftest,
)
from .linear_probe import compute_class_weights, fit_linear_probe
from .models import (
    ModelGateError,
    build_arm_model,
    build_param_groups,
    load_trainable_state_dict,
    trainable_state_dict,
    verify_arm_model_gates,
)

__all__ = [
    "CheckpointTracker",
    "ModelGateError",
    "TrainingEngineError",
    "build_arm_model",
    "build_param_groups",
    "build_run_manifest",
    "compute_class_weights",
    "create_warmup_cosine_lambda",
    "execute_encoder_run",
    "execute_lp_run",
    "fit_linear_probe",
    "load_trainable_state_dict",
    "run_config_hash",
    "run_training_selftest",
    "trainable_state_dict",
    "verify_arm_model_gates",
]
