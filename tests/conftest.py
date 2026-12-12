"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def cfg(repo_root):
    from wb_adapt.config import load_configs
    return load_configs(repo_root, "local")


@pytest.fixture(scope="session")
def all_runs(cfg):
    from wb_adapt.workload import materialize_all_runs
    return materialize_all_runs(cfg.protocol)
