"""CLI command implementation for Stage 3 frozen-CLIP pilot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import load_configs
from .experiments.pilot import PilotError, build_pilot_plan, run_pilot
from .logging import setup_logging


def cmd_pilot(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    if args.dry_run:
        plan = build_pilot_plan(root, cfg)
        print(json.dumps(plan, indent=2, default=str))
        return 0

    log_path = Path(cfg.paths["work_root"]) / "logs" / "pilot.jsonl"
    setup_logging(json_log_path=log_path)
    try:
        report = run_pilot(
            root,
            cfg,
            skip_equiv_check=args.skip_equiv_check,
            batch_size=args.batch_size,
        )
    except (PilotError, RuntimeError) as exc:
        print(f"PILOT ERROR: {exc}", file=sys.stderr)
        return 1

    summary = {
        "stage": report["stage"],
        "profile": report["profile"],
        "test_access": report["test_access"],
        "preprocessing_equivalence": report["preprocessing_equivalence"],
        "lp_rule_a_epoch": report["linear_probe"]["rule_a_epoch"],
        "lp_rule_a_tdwa": report["linear_probe"]["rule_a_metrics"]["tdwa"],
        "lp_rule_b_epoch": report["linear_probe"]["rule_b_epoch"],
        "lp_rule_b_wga": report["linear_probe"]["rule_b_metrics"]["wga"],
        "dfr_selected_c": report["dfr"]["fit_report"]["selected_c"],
        "dfr_wga": report["dfr"]["selection_half_metrics"]["wga"],
        "dfr_recovery_gap": report["dfr"]["recovery_gap_vs_lp_rule_b"],
        "sdfr_wga": report["s_dfr"]["selection_half_metrics"]["wga"],
        "ceiling_risk": report["ceiling_risk"],
        "timing_seconds": report["timing_seconds"],
        "peak_memory_mb": report["peak_memory_mb"],
        "artifact_commit_ids": report["artifact_commit_ids"],
    }
    print(json.dumps(summary, indent=2, default=str))
    return 0
