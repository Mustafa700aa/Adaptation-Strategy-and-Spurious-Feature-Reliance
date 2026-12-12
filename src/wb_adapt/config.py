"""Configuration loading API: strict YAML loading, canonical hashing, and
the AllConfigs container. Validators live in ``config_schemas``; the
locked-protocol cross-check lives in ``protocol_check``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from . import config_schemas as _cs
from .config_schemas import ConfigError, require_keys  # noqa: F401 re-export


class ProtocolViolationError(ConfigError):
    """Raised when configuration values disagree with the locked protocol."""


def load_yaml(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"configuration root must be a mapping: {path}")
    return data


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def config_hash(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


@dataclass
class AllConfigs:
    protocol: dict
    dataset: dict
    model: dict
    training: dict
    learning_rates: dict
    arms: dict
    paths: dict
    contrasts: dict
    bootstrap: dict

    @property
    def profile(self) -> str:
        return str(self.paths["profile"])

    def canonical_run_base(self) -> dict:
        """Canonical, hashable summary of every locked aspect of a run."""
        return {
            "protocol_schema_version": self.protocol["schema_version"],
            "dataset": {
                "repository": self.dataset["repository"],
                "revision": self.dataset["revision"],
                "parquet_sha256": self.dataset["parquet_sha256"],
            },
            "model": {
                "model_id": self.model["model_id"],
                "revision": self.model["revision"],
                "classifier": self.model["classifier"],
            },
            "training": {
                k: self.training[k] for k in (
                    "loss", "optimizer", "weight_decay", "epochs",
                    "physical_batch_size", "gradient_accumulation",
                    "effective_batch_size", "gradient_clip_global_norm",
                    "precision", "augmentation", "scheduler",
                )
            },
        }


def load_configs(
    repo_root: str | Path,
    profile: str = "local",
    *,
    validate_against_constants: bool = True,
) -> AllConfigs:
    """Load and validate every configuration file for the given profile."""
    root = Path(repo_root)
    if profile not in ("local", "colab"):
        raise ConfigError(f"unknown profile: {profile!r}")

    protocol = load_yaml(root / "configs" / "protocol.yaml")
    _cs.validate_protocol(protocol)

    dataset = load_yaml(root / "configs" / "dataset.yaml")
    _cs.validate_dataset(dataset)

    model = load_yaml(root / "configs" / "model.yaml")
    _cs.validate_model(model)

    training = load_yaml(root / "configs" / "training.yaml")
    _cs.validate_training(training)

    learning_rates = load_yaml(root / "configs" / "learning_rates.yaml")
    _cs.validate_learning_rates(learning_rates)

    arms: dict[str, dict] = {}
    for arm in list(protocol["arms"]):
        arm_data = load_yaml(root / "configs" / "arms" / f"{arm}.yaml")
        _cs.validate_arm(arm, arm_data)
        arms[arm] = arm_data

    paths = load_yaml(root / "configs" / f"paths.{profile}.yaml")
    _cs.validate_paths(paths, profile)

    contrasts = load_yaml(root / "analysis" / "contrasts.yaml")
    _cs.validate_contrasts(contrasts)
    bootstrap = load_yaml(root / "analysis" / "bootstrap.yaml")
    _cs.validate_bootstrap(bootstrap)

    cfg = AllConfigs(
        protocol=protocol, dataset=dataset, model=model, training=training,
        learning_rates=learning_rates, arms=arms, paths=paths,
        contrasts=contrasts, bootstrap=bootstrap,
    )
    if validate_against_constants:
        from .protocol_check import validate_all_against_constants
        validate_all_against_constants(cfg)
    return cfg
