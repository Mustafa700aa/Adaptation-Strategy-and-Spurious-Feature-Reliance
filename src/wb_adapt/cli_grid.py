"""CLI commands for Stage 6 (core grid) and Stage 8 (sensitivity grid)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import load_configs
from .experiments.grid import GridExecutionError, build_grid_queue, run_grid
from .logging import setup_logging


def _run_block_cmd(args, *, block: str, prefix: str) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    if args.dry_run:
        plan = build_grid_queue(
            root,
            cfg,
            block=block,
            levels=args.levels,
            arms=args.arms,
            replicates=args.replicates,
        )
        print(json.dumps(plan, indent=2, default=str))
        return 0

    log_path = Path(cfg.paths["work_root"]) / "logs" / f"{block}.jsonl"
    setup_logging(json_log_path=log_path)
    try:
        summary = run_grid(
            root,
            cfg,
            block=block,
            levels=args.levels,
            arms=args.arms,
            replicates=args.replicates,
            limit=args.limit,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    except (GridExecutionError, RuntimeError) as exc:
        print(f"{prefix} ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_core(args) -> int:
    return _run_block_cmd(args, block="core", prefix="CORE")


def cmd_sensitivity(args) -> int:
    return _run_block_cmd(args, block="sensitivity", prefix="SENSITIVITY")
