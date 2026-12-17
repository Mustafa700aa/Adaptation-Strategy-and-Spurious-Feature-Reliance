"""Stage 4 checkpoint selection (Rule A/B with dedup), atomic resume, and manifests."""

from __future__ import annotations

import os
import platform
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .. import __version__, constants
from ..config import AllConfigs
from ..identifiers import RunDefinition
from ..manifest_schema_a import MANIFEST_SCHEMA_VERSION
from ..schemas import validate_manifest


def atomic_torch_save(path: str | Path, obj: Any) -> Path:
    """Atomically write a PyTorch checkpoint via tempfile + fsync + os.replace."""
    import torch

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp"
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        torch.save(obj, tmp)
        with tmp.open("rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    return target


def capture_rng_states(loader_generator: Any = None) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU/CUDA, and DataLoader generator states."""
    states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    try:
        import torch
        states["torch_cpu"] = torch.get_rng_state()
        states["torch_cuda"] = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
    except ImportError:
        states["torch_cpu"] = None
        states["torch_cuda"] = None
    if loader_generator is not None and hasattr(loader_generator, "get_state"):
        states["loader_generator"] = loader_generator.get_state()
    else:
        states["loader_generator"] = None
    return states


def restore_rng_states(states: dict[str, Any], loader_generator: Any = None) -> None:
    """Restore RNG states saved by ``capture_rng_states``."""
    if states.get("python") is not None:
        random.setstate(states["python"])
    if states.get("numpy") is not None:
        np.random.set_state(states["numpy"])
    if states.get("torch_cpu") is not None:
        import torch
        torch.set_rng_state(states["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
        if states.get("torch_cuda") is not None and torch.cuda.is_available():
            cuda_states = [
                s.detach().to(device="cpu", dtype=torch.uint8)
                for s in states["torch_cuda"]
            ]
            torch.cuda.set_rng_state_all(cuda_states)
    if (
        loader_generator is not None
        and states.get("loader_generator") is not None
        and hasattr(loader_generator, "set_state")
    ):
        import torch
        lg = states["loader_generator"]
        if hasattr(lg, "detach"):
            lg = lg.detach().to(device="cpu", dtype=torch.uint8)
        loader_generator.set_state(lg)


class CheckpointTracker:
    """Maintain best Rule-A (TDWA) and Rule-B (WGA) checkpoints with dedup."""

    def __init__(self, ckpt_dir: str | Path, *, suffix: str = ".pt"):
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.suffix = suffix
        self.best_a_score: float = -1.0
        self.best_b_score: float = -1.0
        self.rule_a_epoch: int | None = None
        self.rule_b_epoch: int | None = None
        self.rule_a_path: Path | None = None
        self.rule_b_path: Path | None = None

    @property
    def shared_checkpoint(self) -> bool:
        return (
            self.rule_a_epoch is not None
            and self.rule_a_epoch == self.rule_b_epoch
        )

    def to_state(self) -> dict[str, Any]:
        return {
            "best_a_score": self.best_a_score,
            "best_b_score": self.best_b_score,
            "rule_a_epoch": self.rule_a_epoch,
            "rule_b_epoch": self.rule_b_epoch,
            "rule_a_path": str(self.rule_a_path) if self.rule_a_path else None,
            "rule_b_path": str(self.rule_b_path) if self.rule_b_path else None,
        }

    @classmethod
    def from_state(cls, ckpt_dir: str | Path, state: dict[str, Any], *, suffix: str = ".pt") -> "CheckpointTracker":
        tracker = cls(ckpt_dir, suffix=suffix)
        tracker.best_a_score = float(state["best_a_score"])
        tracker.best_b_score = float(state["best_b_score"])
        tracker.rule_a_epoch = state["rule_a_epoch"]
        tracker.rule_b_epoch = state["rule_b_epoch"]
        tracker.rule_a_path = Path(state["rule_a_path"]) if state["rule_a_path"] else None
        tracker.rule_b_path = Path(state["rule_b_path"]) if state["rule_b_path"] else None
        return tracker

    def update(
        self,
        epoch: int,
        metrics: dict[str, Any],
        save_fn: Callable[[Path], None],
    ) -> tuple[bool, bool]:
        """Save improved Rule-A / Rule-B checkpoints; deduplicate on shared epoch."""
        tdwa = float(metrics["tdwa"])
        wga = float(metrics["wga"])
        improved_a = tdwa > self.best_a_score
        improved_b = wga > self.best_b_score
        if not improved_a and not improved_b:
            return False, False

        old_paths = {p for p in (self.rule_a_path, self.rule_b_path) if p is not None}
        if improved_a:
            self.best_a_score = tdwa
            self.rule_a_epoch = int(epoch)
        if improved_b:
            self.best_b_score = wga
            self.rule_b_epoch = int(epoch)

        if self.shared_checkpoint:
            shared = self.ckpt_dir / f"best_shared_ep{epoch:02d}{self.suffix}"
            save_fn(shared)
            self.rule_a_path = shared
            self.rule_b_path = shared
        else:
            if improved_a:
                pa = self.ckpt_dir / f"best_rule_a_ep{epoch:02d}{self.suffix}"
                save_fn(pa)
                self.rule_a_path = pa
            if improved_b:
                pb = self.ckpt_dir / f"best_rule_b_ep{epoch:02d}{self.suffix}"
                save_fn(pb)
                self.rule_b_path = pb

        active = {p for p in (self.rule_a_path, self.rule_b_path) if p is not None}
        for stale in old_paths - active:
            if stale.is_file():
                stale.unlink()
        return improved_a, improved_b


def git_code_metadata(repo_root: Path) -> dict[str, Any]:
    def _run(args: list[str]) -> str | None:
        try:
            res = subprocess.run(
                ["git", "-C", str(repo_root), *args],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return res.stdout.strip() if res.returncode == 0 else None
        except OSError:
            return None

    commit = _run(["rev-parse", "HEAD"])
    dirty = _run(["status", "--porcelain"])
    return {
        "git_commit": commit,
        "git_dirty": bool(dirty) if dirty is not None else False,
        "package_version": __version__,
    }


def runtime_env_metadata() -> dict[str, Any]:
    packages: dict[str, str] = {}
    gpu = None
    cuda = None
    for pkg in ("numpy", "scipy", "sklearn", "torch", "transformers", "peft"):
        try:
            mod = __import__(pkg)
            packages[pkg] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass
    try:
        import torch
        cuda = torch.version.cuda
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return {
        "python": platform.python_version(),
        "gpu": gpu,
        "cuda": cuda,
        "packages": packages,
    }


def build_run_manifest(
    *,
    defn: RunDefinition,
    cfg: AllConfigs,
    repo_root: Path,
    config_sha256: str,
    status: str,
    parquet_sha256: dict[str, str],
    subset_manifest: str | None,
    subset_manifest_sha256: str | None,
    group_counts: dict[str, int],
    model_info: dict[str, Any],
    learning_rates: dict[str, float],
    class_weights: dict[str, float] | None,
    optimizer_steps: int,
    final_window_size: int,
    gradient_checkpointing: bool,
    attempts: list[dict[str, Any]],
    per_epoch_validation_file: str,
    tracker: CheckpointTracker,
    artifacts: dict[str, Any],
    quality_gates: dict[str, Any],
    result_json: str,
    stdout_log: str | None = None,
) -> dict[str, Any]:
    """Assemble and schema-validate a Phase 3 Section 11.2 run manifest."""
    loss_name = (
        "class_weighted_cross_entropy"
        if defn.loss == "class_weighted"
        else "unweighted_cross_entropy"
    )
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": defn.run_id,
        "config_sha256": config_sha256,
        "block": defn.block,
        "run_type": defn.run_type,
        "arm": defn.arm,
        "level_pct": int(defn.level_pct),
        "loss": defn.loss,
        "status": status,
        "code": git_code_metadata(repo_root),
        "dataset": {
            "repository": cfg.dataset["repository"],
            "revision": cfg.dataset["revision"],
            "parquet_sha256": parquet_sha256,
            "subset_manifest": subset_manifest,
            "subset_manifest_sha256": subset_manifest_sha256,
            "group_counts": group_counts,
        },
        "model": {
            "model_id": cfg.model["model_id"],
            "revision": cfg.model["revision"],
            "arm": defn.arm,
            "trainable_parameter_count": int(model_info["trainable_parameter_count"]),
            "initial_head_sha256": model_info.get("initial_head_sha256"),
            "lora": model_info.get("lora"),
        },
        "seeds": {
            "subset": defn.subset_seed,
            "training": defn.training_seed,
            "tuning": defn.tuning_seed,
            "dfr_cv": None,
            "dfr_fits": None,
        },
        "training": {
            "loss": loss_name,
            "class_weights": class_weights,
            "learning_rates": learning_rates,
            "optimizer": constants.TRAINING_LOCKED["optimizer"],
            "weight_decay": float(constants.TRAINING_LOCKED["weight_decay"]),
            "epochs": int(constants.TRAINING_LOCKED["epochs"]),
            "physical_batch_size": int(constants.TRAINING_LOCKED["physical_batch_size"]),
            "gradient_accumulation": int(constants.TRAINING_LOCKED["gradient_accumulation"]),
            "optimizer_steps": int(optimizer_steps),
            "final_window_size": int(final_window_size),
            "gradient_clip_global_norm": float(constants.TRAINING_LOCKED["gradient_clip_global_norm"]),
            "precision": constants.TRAINING_LOCKED["precision"],
            "gradient_checkpointing": bool(gradient_checkpointing),
        },
        "environment": runtime_env_metadata(),
        "attempts": attempts,
        "selection": {
            "per_epoch_validation_file": per_epoch_validation_file,
            "rule_a_epoch": tracker.rule_a_epoch,
            "rule_b_epoch": tracker.rule_b_epoch,
            "rule_a_checkpoint": str(tracker.rule_a_path) if tracker.rule_a_path else None,
            "rule_b_checkpoint": str(tracker.rule_b_path) if tracker.rule_b_path else None,
            "shared_checkpoint": tracker.shared_checkpoint,
        },
        "artifacts": artifacts,
        "quality_gates": quality_gates,
        "result_json": result_json,
        "stdout_log": stdout_log,
        "test_access": {"permitted": False, "freeze_tag": None},
    }
    validate_manifest(manifest)
    return manifest
