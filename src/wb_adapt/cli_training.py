"""CLI commands for Stage 4 training engine verification and dry-run inspection."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from .config import load_configs
from .training.engine import run_training_selftest
from .training.linear_probe import compute_class_weights
from .training.subset_loader import load_subset_ids, load_validation_halves
from .workload import materialize_all_runs


def cmd_training_selftest(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    report = run_training_selftest(root, cfg)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report["pass"] else 1


def cmd_training_dry_run(args) -> int:
    root = Path(args.repo_root).resolve()
    cfg = load_configs(root, args.profile)
    defs = {d.run_id: d for d in materialize_all_runs(cfg.protocol)}
    if args.run_id not in defs:
        print(f"unknown run_id: {args.run_id}", file=sys.stderr)
        return 1
    defn = defs[args.run_id]
    rep = 1 if defn.block == "tuning" else int(defn.replicate)
    ids, rel_m, sha_m, counts = load_subset_ids(root, rep, defn.level_pct)
    sel_ids, dfr_ids = load_validation_halves(root)

    n = len(ids)
    phys_bs = int(cfg.training["physical_batch_size"])
    accum = int(cfg.training["gradient_accumulation"])
    epochs = int(cfg.training["epochs"])
    micro = int(math.ceil(n / phys_bs))
    steps_per_ep = int(math.ceil(micro / accum))
    rem = n % (phys_bs * accum)
    final_window = rem if rem != 0 else (phys_bs * accum)

    cw = None
    if defn.loss == "class_weighted":
        n0 = counts["0,0"] + counts["0,1"]
        n1 = counts["1,0"] + counts["1,1"]
        cw = compute_class_weights([0] * n0 + [1] * n1)

    out = {
        "stage": 4,
        "run": defn.to_dict(),
        "subset_manifest": rel_m,
        "subset_manifest_sha256": sha_m,
        "train_examples": n,
        "group_counts": counts,
        "validation_selection_half": len(sel_ids),
        "validation_dfr_half": len(dfr_ids),
        "optimizer_steps_per_epoch": steps_per_ep,
        "total_optimizer_steps": epochs * steps_per_ep,
        "final_window_size": final_window,
        "class_weights": cw,
        "arm_config": cfg.arms[defn.arm],
        "test_access_permitted": False,
    }
    print(json.dumps(out, indent=2, default=str))
    return 0
