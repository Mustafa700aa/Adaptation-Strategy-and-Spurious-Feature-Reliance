# wb-adapt command-line interface (argparse assembly and dispatch).
# Stage 1: env verify, config validate/materialize, status, storage self-test.
# Stage 2: data verify / create-validation-split / create-subsets /
# verify-subsets. Later-stage commands are registered but refuse to run
# until their implementation stage, keeping the interface stable.

from __future__ import annotations

import argparse
import sys

from . import STAGE
from .cli_commands import (cmd_config_materialize, cmd_config_validate,
                           cmd_env_verify, cmd_status)
from .cli_data import (cmd_create_subsets, cmd_create_validation_split,
                       cmd_data_download, cmd_data_verify, cmd_verify_subsets)
from .cli_pilot import cmd_pilot
from .cli_selftest import cmd_storage_selftest
from .cli_training import cmd_training_dry_run, cmd_training_selftest
from .cli_tune import cmd_tune
from .config import ConfigError

STAGE_OF_COMMAND = {
    'core': 6,
    'diagnostics': 7, 'sensitivity': 8, 'release': 9, 'test': 9,
    'analysis': 9,
}


def _cmd_not_implemented(args) -> int:
    stage = STAGE_OF_COMMAND[args.command]
    print(f'wb-adapt {args.command} is implemented in Stage {stage} '
          f'(current stage: {STAGE}). Refusing to run.', file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='wb-adapt',
        description='Reproducible implementation: Adaptation Under '
                    'Minority-Group Reduction (CLIP ViT-B/16, Waterbirds)')
    parser.add_argument('--repo-root', default='.', help='repository root')
    repo_parent = argparse.ArgumentParser(add_help=False)
    repo_parent.add_argument(
        '--repo-root', default=argparse.SUPPRESS, help='repository root'
    )
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('env', help='environment verification')
    esub = p.add_subparsers(dest='env_command', required=True)
    pv = esub.add_parser('verify', parents=[repo_parent])
    pv.add_argument('--profile', choices=['local', 'colab'], default='local')
    pv.set_defaults(func=cmd_env_verify)

    p = sub.add_parser('config', help='configuration commands')
    csub = p.add_subparsers(dest='config_command', required=True)
    pv = csub.add_parser('validate', parents=[repo_parent])
    pv.add_argument('--profile', choices=['local', 'colab'], default='local')
    pv.set_defaults(func=cmd_config_validate)
    pm = csub.add_parser('materialize', parents=[repo_parent])
    pm.add_argument('--profile', choices=['local', 'colab'], default='local')
    pm.set_defaults(func=cmd_config_materialize)

    p = sub.add_parser('status', parents=[repo_parent], help='ledger status summary')
    p.add_argument('--profile', choices=['local', 'colab'], default='local')
    p.set_defaults(func=cmd_status)

    p = sub.add_parser('storage', help='storage safety checks')
    ssub = p.add_subparsers(dest='storage_command', required=True)
    ps = ssub.add_parser('self-test', parents=[repo_parent])
    ps.set_defaults(func=cmd_storage_selftest)

    p = sub.add_parser('data', help='dataset integrity and splits (Stage 2)')
    dsub = p.add_subparsers(dest='data_command', required=True)
    pd = dsub.add_parser('download', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.set_defaults(func=cmd_data_download)
    pd = dsub.add_parser('verify', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.set_defaults(func=cmd_data_verify)
    pd = dsub.add_parser('create-validation-split', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.set_defaults(func=cmd_create_validation_split)
    pd = dsub.add_parser('create-subsets', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.set_defaults(func=cmd_create_subsets)
    pd = dsub.add_parser('verify-subsets', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.set_defaults(func=cmd_verify_subsets)

    p = sub.add_parser('pilot', parents=[repo_parent], help='frozen-CLIP pilot (Stage 3)')
    p.add_argument('--profile', choices=['local', 'colab'], default='local')
    p.add_argument('--dry-run', action='store_true',
                   help='validate manifests and print the pilot plan without GPU/torch')
    p.add_argument('--skip-equiv-check', action='store_true',
                   help='skip CLIPProcessor equivalence check (for synthetic tests only)')
    p.add_argument('--batch-size', type=int, default=64)
    p.set_defaults(func=cmd_pilot)

    p = sub.add_parser('training', help='training engine checks (Stage 4)')
    tsub = p.add_subparsers(dest='training_command', required=True)
    pt = tsub.add_parser('self-test', parents=[repo_parent])
    pt.add_argument('--profile', choices=['local', 'colab'], default='local')
    pt.set_defaults(func=cmd_training_selftest)
    pd = tsub.add_parser('dry-run', parents=[repo_parent])
    pd.add_argument('--profile', choices=['local', 'colab'], default='local')
    pd.add_argument('--run-id', required=True)
    pd.set_defaults(func=cmd_training_dry_run)

    p = sub.add_parser('tune', parents=[repo_parent], help='learning-rate tuning (Stage 5)')
    p.add_argument('--profile', choices=['local', 'colab'], default='local')
    p.add_argument('--dry-run', action='store_true',
                   help='inspect the 24-run tuning queue and statuses')
    p.add_argument('--arms', nargs='+',
                   choices=['lp', 'lora_4', 'lora_16', 'lora_64', 'full_ft'],
                   default=None, help='optional subset of arms to tune')
    p.add_argument('--limit', type=int, default=None,
                   help='maximum number of pending runs to execute in this call')
    p.add_argument('--gradient-checkpointing', action='store_true',
                   help='enable gradient checkpointing for full_ft if needed')
    p.set_defaults(func=cmd_tune)

    for name, help_text in [
        ('core', 'core experimental grid (Stage 6)'),
        ('diagnostics', 'DFR/s-DFR diagnostics (Stage 7)'),
        ('sensitivity', 'class-weighted sensitivity (Stage 8)'),
        ('release', 'protocol freeze (Stage 9)'),
        ('test', 'sealed test evaluation (Stage 9)'),
        ('analysis', 'statistics and reporting (Stage 9)'),
    ]:
        p = sub.add_parser(name, parents=[repo_parent], help=help_text)
        p.set_defaults(func=_cmd_not_implemented)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except ConfigError as exc:
        print(f'CONFIG ERROR: {exc}', file=sys.stderr)
        return 1
