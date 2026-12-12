"""Run identity: stable, human-readable run IDs and run definitions.

The full approved workload (136 encoder runs + 38 LP fits) is materialized
in ``wb_adapt.workload`` from the locked protocol. Run IDs identify runs;
the per-run configuration hash is computed when a run is queued with its
final (e.g. post-LR-freeze) configuration.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

from . import constants


@dataclass(frozen=True)
class RunDefinition:
    run_id: str
    block: str  # tuning | core | sensitivity
    run_type: str  # encoder_training | lp_fit
    arm: str
    level_pct: int
    replicate: Optional[int] = None
    tuning_seed: Optional[int] = None
    lr_candidate: Optional[float] = None
    loss: str = "erm"  # erm | class_weighted

    @property
    def subset_seed(self) -> Optional[int]:
        if self.replicate is None:
            return None
        return constants.PROTOCOL_LOCKED["subset_seeds"][self.replicate - 1]

    @property
    def training_seed(self) -> Optional[int]:
        if self.replicate is None:
            return None
        return constants.PROTOCOL_LOCKED["training_seeds"][self.replicate - 1]

    def to_dict(self) -> dict:
        return asdict(self)


def format_level(level_pct: int) -> str:
    if not isinstance(level_pct, int) or isinstance(level_pct, bool) or level_pct < 0:
        raise ValueError(f"invalid level: {level_pct!r}")
    return f"{level_pct:03d}"


def _format_lr(lr: float) -> str:
    return f"{lr:.1e}"


def build_run_id(
    *,
    block: str,
    arm: str,
    level_pct: int,
    run_type: str,
    replicate: Optional[int] = None,
    tuning_seed: Optional[int] = None,
    lr_candidate: Optional[float] = None,
    loss: str,
) -> str:
    parts = [block, arm, f"level_{format_level(level_pct)}"]
    if replicate is not None:
        parts.append(f"replicate_{replicate}")
    if tuning_seed is not None:
        parts.append(f"tuning_seed_{tuning_seed}")
    if lr_candidate is not None:
        parts.append(f"lr_{_format_lr(lr_candidate)}")
    if run_type == "lp_fit":
        parts.append("lp")
    parts.append(loss)
    return "__".join(parts)


def parse_run_id(run_id: str) -> dict:
    """Parse a run_id into its semantic components (inverse of build_run_id)."""
    parts = run_id.split("__")
    if len(parts) < 4:
        raise ValueError(f"malformed run_id: {run_id!r}")
    info: dict = {"block": parts[0], "arm": parts[1], "loss": parts[-1]}
    level_token = parts[2]
    if not level_token.startswith("level_"):
        raise ValueError(f"malformed level token in run_id: {run_id!r}")
    info["level_pct"] = int(level_token.removeprefix("level_"))
    for token in parts[3:-1]:
        if token.startswith("replicate_"):
            info["replicate"] = int(token.removeprefix("replicate_"))
        elif token.startswith("tuning_seed_"):
            info["tuning_seed"] = int(token.removeprefix("tuning_seed_"))
        elif token.startswith("lr_"):
            info["lr_candidate"] = float(token.removeprefix("lr_"))
        elif token == "lp":
            info["lp_marker"] = True
        else:
            raise ValueError(f"unknown token {token!r} in run_id: {run_id!r}")
    if info.get("lp_marker") or info["arm"] == "lp":
        info["run_type"] = "lp_fit"
    else:
        info["run_type"] = "encoder_training"
    return info
