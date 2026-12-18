"""CLI command implementation for Stage 7 DFR, s-DFR, and drift diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import load_configs
from .experiments.diagnostics_runner import (
    DiagnosticsError,
    build_diagnostics_queue,
    run_diagnostics,
)
from .logging import setup_logging


def cmd_diagnostics(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    if args.dry_run:
        try:
            plan = build_diagnostics_queue(
                root, cfg, blocks=args.blocks, arms=args.arms
            )
        except DiagnosticsError as exc:
            print(f"DIAGNOSTICS ERROR: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(plan, indent=2, default=str))
        return 0

    log_path = Path(cfg.paths["work_root"]) / "logs" / "diagnostics.jsonl"
    setup_logging(json_log_path=log_path)
    try:
        summary = run_diagnostics(
            root,
            cfg,
            blocks=args.blocks,
            arms=args.arms,
            limit=args.limit,
        )
    except (DiagnosticsError, RuntimeError) as exc:
        print(f"DIAGNOSTICS ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, default=str))
    return 0
