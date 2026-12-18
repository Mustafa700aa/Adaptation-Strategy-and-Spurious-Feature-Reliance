"""CLI command implementations for Stage 9: release, test, and analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .analysis.report import AnalysisError, run_analysis
from .config import load_configs
from .experiments.release import ReleaseError, create_protocol_freeze
from .experiments.test_eval import (
    TestEvaluationError,
    build_test_eval_plan,
    run_test_evaluation,
)
from .logging import setup_logging
from .storage.sealed_test import SealedTestAccessError


def cmd_release(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    try:
        out = create_protocol_freeze(root, cfg, freeze_tag=args.tag)
    except ReleaseError as exc:
        print(f"RELEASE ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_test(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    if args.dry_run:
        plan = build_test_eval_plan(root, cfg)
        print(json.dumps(plan, indent=2, default=str))
        return 0

    log_path = Path(cfg.paths["work_root"]) / "logs" / "test_eval.jsonl"
    setup_logging(json_log_path=log_path)
    try:
        out = run_test_evaluation(root, cfg, batch_size=args.batch_size)
    except (SealedTestAccessError, TestEvaluationError, RuntimeError) as exc:
        print(f"TEST EVAL ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0


def cmd_analysis(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    try:
        out = run_analysis(root, cfg, resamples=args.resamples)
    except (SealedTestAccessError, AnalysisError, RuntimeError) as exc:
        print(f"ANALYSIS ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, indent=2, default=str))
    return 0
