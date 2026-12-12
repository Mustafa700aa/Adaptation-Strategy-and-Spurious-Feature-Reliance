"""Deterministic materialization of the complete approved workload.

Materializes exactly the locked accounting:
- tuning:    16 encoder runs + 8 LP fits (level 100, seeds 4701/4702)
- core:      80 encoder runs + 20 LP fits (4 levels x 5 replicates, ERM)
- sensitivity: 40 encoder runs + 10 LP fits (100%/5%, class-weighted)
Any disagreement with the locked accounting raises RunAccountingError.
"""

from __future__ import annotations

from typing import Any

from . import constants
from .identifiers import RunDefinition, build_run_id


class RunAccountingError(Exception):
    """Raised when the materialized workload disagrees with the locked accounting."""


def _tuning_candidate_key(arm: str) -> str:
    return "encoder" if arm == "full_ft" else "adapter"


def _encoder_run(block, arm, level, *, rep=None, ts=None, lr=None, loss) -> RunDefinition:
    return RunDefinition(
        run_id=build_run_id(
            block=block, arm=arm, level_pct=level,
            run_type="encoder_training", replicate=rep, tuning_seed=ts,
            lr_candidate=lr, loss=loss,
        ),
        block=block, run_type="encoder_training", arm=arm,
        level_pct=level, replicate=rep, tuning_seed=ts, lr_candidate=lr, loss=loss,
    )


def _lp_run(block, level, *, rep=None, ts=None, lr=None, loss) -> RunDefinition:
    return RunDefinition(
        run_id=build_run_id(
            block=block, arm="lp", level_pct=level,
            run_type="lp_fit", replicate=rep, tuning_seed=ts,
            lr_candidate=lr, loss=loss,
        ),
        block=block, run_type="lp_fit", arm="lp",
        level_pct=level, replicate=rep, tuning_seed=ts, lr_candidate=lr, loss=loss,
    )


def materialize_all_runs(protocol: dict[str, Any]) -> list[RunDefinition]:
    trainable_arms = list(protocol["trainable_arms"])
    levels = [int(v) for v in protocol["scarcity_levels_pct"]]
    sens_levels = [int(v) for v in protocol["sensitivity_scarcity_levels_pct"]]
    n_reps = int(protocol["replicates"])
    tuning_seeds = [int(s) for s in protocol["tuning_seeds"]]

    defs: list[RunDefinition] = []

    # --- tuning block: level 100 only, ERM ---
    for arm in trainable_arms:
        key = _tuning_candidate_key(arm)
        for lr in constants.LR_CANDIDATES_LOCKED[arm][key]:
            for ts in tuning_seeds:
                defs.append(_encoder_run("tuning", arm, 100, ts=ts, lr=lr, loss="erm"))
    for lr in constants.LR_CANDIDATES_LOCKED["lp"]["head"]:
        for ts in tuning_seeds:
            defs.append(_lp_run("tuning", 100, ts=ts, lr=lr, loss="erm"))

    # --- core block: all levels, all replicates, ERM ---
    for arm in trainable_arms:
        for level in levels:
            for rep in range(1, n_reps + 1):
                defs.append(_encoder_run("core", arm, level, rep=rep, loss="erm"))
    for level in levels:
        for rep in range(1, n_reps + 1):
            defs.append(_lp_run("core", level, rep=rep, loss="erm"))

    # --- sensitivity block: 100%/5%, class-weighted ---
    for arm in trainable_arms:
        for level in sens_levels:
            for rep in range(1, n_reps + 1):
                defs.append(
                    _encoder_run("sensitivity", arm, level, rep=rep, loss="class_weighted")
                )
    for level in sens_levels:
        for rep in range(1, n_reps + 1):
            defs.append(_lp_run("sensitivity", level, rep=rep, loss="class_weighted"))

    verify_run_accounting(defs)
    return defs


def run_accounting(defs: list[RunDefinition]) -> dict[str, int]:
    counts: dict[str, int] = {
        "core_encoder_runs": 0, "core_lp_fits": 0,
        "sensitivity_encoder_runs": 0, "sensitivity_lp_fits": 0,
        "tuning_encoder_runs": 0, "tuning_lp_fits": 0,
        "total_encoder_runs": 0, "total_lp_fits": 0, "total_runs": 0,
    }
    for d in defs:
        suffix = "encoder_runs" if d.run_type == "encoder_training" else "lp_fits"
        counts[f"{d.block}_{suffix}"] += 1
    counts["total_encoder_runs"] = (
        counts["core_encoder_runs"]
        + counts["sensitivity_encoder_runs"]
        + counts["tuning_encoder_runs"]
    )
    counts["total_lp_fits"] = (
        counts["core_lp_fits"]
        + counts["sensitivity_lp_fits"]
        + counts["tuning_lp_fits"]
    )
    counts["total_runs"] = counts["total_encoder_runs"] + counts["total_lp_fits"]
    return counts


def verify_run_accounting(defs: list[RunDefinition]) -> dict[str, int]:
    counts = run_accounting(defs)
    for field, value in constants.WORKLOAD_ACCOUNTING.items():
        if counts.get(field) != value:
            raise RunAccountingError(
                f"workload accounting mismatch for {field}: "
                f"materialized {counts.get(field)} != locked {value}"
            )
    return counts
