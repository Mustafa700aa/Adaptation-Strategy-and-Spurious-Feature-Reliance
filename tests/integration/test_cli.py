"""Integration tests for the wb-adapt CLI (in-process)."""

from __future__ import annotations

import json

import pytest

from wb_adapt.cli import main


@pytest.fixture(scope="module")
def repo(repo_root):
    return str(repo_root)


def test_env_verify_exits_zero(capsys, repo):
    assert main(["--repo-root", repo, "env", "verify",
                 "--profile", "local"]) == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["config_valid"] is True
    assert report["python_ok"] is True


def test_config_validate_exits_zero(capsys, repo):
    assert main(["--repo-root", repo, "config", "validate",
                 "--profile", "local"]) == 0
    assert "config valid" in capsys.readouterr().out


def test_config_materialize_creates_ledger(capsys, repo, repo_root):
    ledger = repo_root / "runs" / "execution_ledger.json"
    if ledger.is_file():
        ledger.unlink()
        bak = ledger.with_suffix(".json.bak")
        if bak.is_file():
            bak.unlink()
    assert main(["--repo-root", repo, "config", "materialize",
                 "--profile", "local"]) == 0
    out = capsys.readouterr().out
    counts = json.loads(out[out.index("{"):])
    assert counts["total_encoder_runs"] == 136
    assert counts["total_lp_fits"] == 38


def test_config_materialize_is_idempotent(capsys, repo):
    assert main(["--repo-root", repo, "config", "materialize",
                 "--profile", "local"]) == 0
    assert "already materialized" in capsys.readouterr().out


def test_status_reports_planned_not_completed(capsys, repo):
    assert main(["--repo-root", repo, "status", "--profile", "local"]) == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["counts"]["total"] == 174
    assert report["counts"]["completed_verified"] == 0
    assert report["accounting"]["total_encoder_runs"] == 136
    assert report["accounting"]["total_lp_fits"] == 38


def test_status_without_ledger_fails(capsys, tmp_path, repo):
    # A repo root with configs but no materialized ledger: point at a
    # temp dir whose ledger path does not exist yet.
    import shutil
    temp_repo = tmp_path / "repo"
    shutil.copytree(repo, temp_repo,
                    ignore=shutil.ignore_patterns("runs", "_local_work"))
    ledger = temp_repo / "runs" / "execution_ledger.json"
    if ledger.is_file():
        ledger.unlink()
    rc = main(["--repo-root", str(temp_repo), "status", "--profile", "local"])
    assert rc == 1


def test_storage_selftest_passes(capsys, repo):
    assert main(["--repo-root", repo, "storage", "self-test"]) == 0
    out = capsys.readouterr().out
    report = json.loads(out)
    assert report["pass"] is True
    assert report["storage_selftest"]["commit_roundtrip"] is True
    assert report["storage_selftest"]["test_access_denied"] is True


def test_tune_dry_run_exits_zero(capsys, repo):
    rc = main(["tune", "--profile", "local", "--dry-run", "--repo-root", repo])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stage"] == 5
    assert plan["total_tuning_runs"] == 24
    assert plan["test_data_in_tuning"] == "never"


def test_core_and_sensitivity_dry_runs_exit_zero(capsys, repo):
    assert main(["core", "--profile", "local", "--dry-run", "--repo-root", repo]) == 0
    core_plan = json.loads(capsys.readouterr().out)
    assert core_plan["stage"] == 6 and core_plan["total_runs"] == 100

    assert main(["sensitivity", "--profile", "local", "--dry-run", "--repo-root", repo]) == 0
    sens_plan = json.loads(capsys.readouterr().out)
    assert sens_plan["stage"] == 8 and sens_plan["total_runs"] == 50


def test_diagnostics_and_test_dry_runs_and_release_gate(capsys, repo):
    assert main(["diagnostics", "--profile", "local", "--dry-run", "--repo-root", repo]) == 0
    diag = json.loads(capsys.readouterr().out)
    assert diag["stage"] == 7 and diag["total_encoder_runs_targeted"] == 120

    assert main(["test", "--profile", "local", "--dry-run", "--repo-root", repo]) == 0
    tplan = json.loads(capsys.readouterr().out)
    assert tplan["stage"] == 9 and tplan["release_gate_satisfied"] is False

    assert main(["release", "--profile", "local", "--repo-root", repo]) == 1
    assert "RELEASE ERROR" in capsys.readouterr().err


def test_training_selftest_exits_zero(capsys, repo):
    rc = main(["--repo-root", repo, "training", "self-test", "--profile", "local"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["pass"] is True


def test_training_dry_run_exits_zero(capsys, repo):
    run_id = "sensitivity__lora_16__level_005__replicate_1__class_weighted"
    rc = main(["training", "dry-run", "--profile", "local", "--run-id", run_id, "--repo-root", repo])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["stage"] == 4
    assert info["train_examples"] == 4567
    assert info["final_window_size"] == 23
    assert info["class_weights"] is not None


def test_pilot_dry_run_exits_zero(capsys, repo):
    rc = main(["--repo-root", repo, "pilot", "--profile", "local", "--dry-run"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["stage"] == 3
    assert plan["validation_partition"] == {"selection_half": 601, "dfr_half": 598}
    assert plan["test_access_permitted"] is False


def test_pilot_without_torch_fails_cleanly(capsys, repo):
    rc = main(["--repo-root", repo, "pilot", "--profile", "local"])
    assert rc == 1
    assert "PILOT ERROR" in capsys.readouterr().err


def test_repo_root_accepted_after_subcommand(capsys, repo):
    assert main(["env", "verify", "--profile", "local", "--repo-root", repo]) == 0
    assert json.loads(capsys.readouterr().out)["config_valid"] is True
    assert main(["status", "--profile", "local", "--repo-root", repo]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["total"] == 174


def test_invalid_config_reports_error(capsys, tmp_path, repo):
    import shutil
    temp_repo = tmp_path / "repo"
    shutil.copytree(repo, temp_repo)
    protocol = temp_repo / "configs" / "protocol.yaml"
    text = protocol.read_text(encoding="utf-8")
    protocol.write_text(text.replace("replicates: 5", "replicates: 3"),
                        encoding="utf-8")
    rc = main(["--repo-root", str(temp_repo), "config", "validate",
               "--profile", "local"])
    assert rc == 1
    assert "CONFIG INVALID" in capsys.readouterr().err
