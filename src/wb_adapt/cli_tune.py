"""CLI command implementation for Stage 5 learning-rate tuning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .config import load_configs
from .experiments.tuning import TuningError, build_tuning_queue, run_tuning
from .logging import setup_logging


def cmd_tune(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    if args.dry_run:
        plan = build_tuning_queue(root, cfg, arms=args.arms)
        print(json.dumps(plan, indent=2, default=str))
        return 0

    log_path = Path(cfg.paths["work_root"]) / "logs" / "tuning.jsonl"
    setup_logging(json_log_path=log_path)
    try:
        summary = run_tuning(
            root,
            cfg,
            arms=args.arms,
            limit=args.limit,
            gradient_checkpointing=args.gradient_checkpointing,
        )
    except (TuningError, RuntimeError) as exc:
        print(f"TUNING ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(summary, indent=2, default=str))
    return 0
