"""CLI command implementations (Stage 1): env verify, config, status."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from . import STAGE, __version__
from .config import ConfigError, load_configs
from .workload import materialize_all_runs, run_accounting


def repo_root_of(args) -> Path:
    return Path(args.repo_root).resolve()


def cmd_env_verify(args) -> int:
    root = repo_root_of(args)
    report = {"package": "wb-adapt", "version": __version__,
              "stage": STAGE, "profile": args.profile}
    ok = True
    if sys.version_info >= (3, 11):
        report["python_ok"] = True
        report["python"] = sys.version.split()[0]
    else:
        report["python_ok"] = False
        ok = False
    try:
        import yaml  # noqa: F401
        import jsonschema  # noqa: F401
        report["required_packages"] = True
    except ImportError as exc:
        report["required_packages"] = f"missing: {exc}"
        ok = False
    try:
        cfg = load_configs(root, args.profile)
        report["config_valid"] = True
        report["protocol_title"] = cfg.protocol["title"]
    except ConfigError as exc:
        report["config_valid"] = f"failed: {exc}"
        ok = False
    if args.profile == "colab":
        try:
            import torch
            report["torch_available"] = True
            report["torch_version"] = torch.__version__
            report["cuda"] = torch.version.cuda
            report["gpu"] = (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
            )
        except ImportError:
            report["torch_available"] = False
            ok = False
        colab_pkgs = {}
        for mod_name in ("transformers", "peft", "datasets", "sklearn",
                         "numpy", "pyarrow", "PIL"):
            try:
                mod = __import__(mod_name)
                colab_pkgs[mod_name] = getattr(mod, "__version__", "installed")
            except ImportError:
                colab_pkgs[mod_name] = None
                ok = False
        report["colab_packages"] = colab_pkgs
    print(json.dumps(report, indent=2, default=str))
    return 0 if ok else 1


def cmd_config_validate(args) -> int:
    try:
        cfg = load_configs(repo_root_of(args), args.profile)
    except ConfigError as exc:
        print(f"CONFIG INVALID: {exc}", file=sys.stderr)
        return 1
    print("config valid: all locked protocol values verified against constants")
    print(f"profile: {cfg.profile}")
    return 0


def ledger_path_of(args, cfg) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else repo_root_of(args) / raw


def cmd_config_materialize(args) -> int:
    root = repo_root_of(args)
    cfg = load_configs(root, args.profile)
    defs = materialize_all_runs(cfg.protocol)
    counts = run_accounting(defs)
    ledger_path = ledger_path_of(args, cfg)
    from .storage.execution_ledger import ExecutionLedger
    if ledger_path.is_file():
        existing = ExecutionLedger.load(ledger_path)
        if set(existing.run_ids()) == {d.run_id for d in defs}:
            print(f"ledger already materialized: {ledger_path}")
            print(json.dumps(existing.counts(), indent=2))
            return 0
        print(f"refusing to overwrite a differing ledger: {ledger_path}",
              file=sys.stderr)
        return 1
    ExecutionLedger.create(ledger_path, defs)
    print(f"ledger created: {ledger_path}")
    print(json.dumps(counts, indent=2))
    return 0


def cmd_status(args) -> int:
    root = repo_root_of(args)
    cfg = load_configs(root, args.profile)
    ledger_path = ledger_path_of(args, cfg)
    if not ledger_path.is_file():
        print(f"no ledger at {ledger_path}; run 'wb-adapt config materialize'",
              file=sys.stderr)
        return 1
    from .storage.execution_ledger import ExecutionLedger
    ledger = ExecutionLedger.load(ledger_path)
    print(json.dumps({
        "ledger": str(ledger_path),
        "counts": ledger.counts(),
        "accounting": ledger.accounting(),
    }, indent=2))
    return 0
