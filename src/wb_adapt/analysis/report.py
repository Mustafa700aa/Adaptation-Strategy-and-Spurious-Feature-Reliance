"""Stage 9 table, figure, and final report generation (Phase 3 Section 12)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import constants
from ..config import AllConfigs
from ..storage.artifacts import ArtifactStore, ArtifactVerificationError
from ..storage.atomic import atomic_write_json, atomic_write_text
from ..storage.execution_ledger import ExecutionLedger
from ..storage.release_gate import ReleaseGate
from ..storage.sealed_test import AccessAudit
from .bootstrap import run_hierarchical_bootstrap


class AnalysisError(RuntimeError):
    """Raised when Stage 9 analysis prerequisites or outputs fail."""


def _artifact_root_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["artifact_root"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _ledger_path_of(repo_root: Path, cfg: AllConfigs) -> Path:
    raw = Path(cfg.paths["ledger_path"])
    return raw if raw.is_absolute() else (repo_root / raw).resolve()


def _load_predictions(repo_root: Path, cfg: AllConfigs) -> dict[tuple[str, str, int, int], dict[str, np.ndarray]]:
    pred_dir = repo_root / "predictions"
    work_root = Path(cfg.paths["work_root"])
    store = ArtifactStore(work_root, _artifact_root_of(repo_root, cfg))
    preds: dict[tuple[str, str, int, int], dict[str, np.ndarray]] = {}
    for blk, levels in (("core", (100, 25, 10, 5)), ("sensitivity", (100, 5))):
        loss = "erm" if blk == "core" else "class_weighted"
        for arm in cfg.protocol["arms"]:
            for lvl in levels:
                for rep in range(1, 6):
                    suffix = "__lp" if arm == "lp" else ""
                    rid = f"{blk}__{arm}__level_{lvl:03d}__replicate_{rep}{suffix}__{loss}"
                    p = pred_dir / f"{rid}.npz"
                    if not p.is_file():
                        try:
                            p, _ = store.read_committed(f"{rid}__test_predictions")
                        except ArtifactVerificationError as exc:
                            raise AnalysisError(f"missing test predictions for {rid}") from exc
                    with np.load(p) as data:
                        preds[(blk, arm, lvl, rep)] = {
                            "ids": data["ids"],
                            "groups": data["groups"],
                            "y": data["y"],
                            "a": data["a"],
                            "pred_rule_a": data["pred_rule_a"],
                            "pred_rule_b": data["pred_rule_b"],
                            "dfr_pred_rule_a": data["dfr_pred_rule_a"],
                            "dfr_pred_rule_b": data["dfr_pred_rule_b"],
                            "sdfr_pred_rule_b": data["sdfr_pred_rule_b"],
                        }
    return preds


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _generate_figures(
    fig_dir: Path,
    boot_res: dict[str, Any],
    drift_rows: list[dict[str, Any]],
) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    cells = boot_res["cells"]
    arms = constants.PROTOCOL_LOCKED["arms"]
    levels = [100, 25, 10, 5]

    def _plot_metric_vs_level(filename: str, mkind: str, ylabel: str, title: str, rule: str = "rule_b"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for arm in arms:
            ys = [cells[f"core__{arm}__level_{l:03d}__{rule}__{mkind}"]["wga_mean"] * 100.0 for l in levels]
            ax.plot([str(l) for l in levels], ys, marker="o", label=arm)
        ax.set_xlabel("Minority-group training level (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        out = fig_dir / filename
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)
        generated.append(str(out))

    _plot_metric_vs_level("fig1_wga_vs_level.png", "head", "Test WGA (%)", "Original-head WGA vs Scarcity (Rule B)")
    _plot_metric_vs_level("fig2_dfr_wga_vs_level.png", "dfr", "DFR-WGA (%)", "DFR-WGA vs Scarcity (Rule B)")
    _plot_metric_vs_level("fig4_sdfr_vs_level.png", "sdfr", "s-DFR WGA (%)", "Background s-DFR vs Scarcity (Rule B)")

    # Fig 3: DFR recovery gap vs scarcity
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for arm in arms:
        ys = [
            (cells[f"core__{arm}__level_{l:03d}__rule_b__dfr"]["wga_mean"]
             - cells[f"core__{arm}__level_{l:03d}__rule_b__head"]["wga_mean"]) * 100.0
            for l in levels
        ]
        ax.plot([str(l) for l in levels], ys, marker="o", label=arm)
    ax.set_xlabel("Minority-group training level (%)")
    ax.set_ylabel("DFR Recovery Gap (pp)")
    ax.set_title("DFR Recovery Gap vs Scarcity (Rule B)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out3 = fig_dir / "fig3_recovery_gap_vs_level.png"
    fig.tight_layout()
    fig.savefig(out3, dpi=150)
    plt.close(fig)
    generated.append(str(out3))

    # Fig 5: LoRA rank comparison vs Full FT at 5%
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    rank_arms = ["lora_4", "lora_16", "lora_64", "full_ft"]
    x = np.arange(len(rank_arms))
    wga_5 = [cells[f"core__{a}__level_005__rule_b__head"]["wga_mean"] * 100.0 for a in rank_arms]
    dfr_5 = [cells[f"core__{a}__level_005__rule_b__dfr"]["wga_mean"] * 100.0 for a in rank_arms]
    ax.bar(x - 0.18, wga_5, width=0.36, label="Head WGA")
    ax.bar(x + 0.18, dfr_5, width=0.36, label="DFR-WGA")
    ax.set_xticks(x)
    ax.set_xticklabels(rank_arms)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("LoRA Rank Comparison vs Full FT at 5% (Rule B)")
    ax.legend()
    out5 = fig_dir / "fig5_lora_rank_5pct.png"
    fig.tight_layout()
    fig.savefig(out5, dpi=150)
    plt.close(fig)
    generated.append(str(out5))

    # Fig 6: Rule A vs Rule B at 5%
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    xa = np.arange(len(arms))
    ra = [cells[f"core__{a}__level_005__rule_a__head"]["wga_mean"] * 100.0 for a in arms]
    rb = [cells[f"core__{a}__level_005__rule_b__head"]["wga_mean"] * 100.0 for a in arms]
    ax.bar(xa - 0.18, ra, width=0.36, label="Rule A (TDWA)")
    ax.bar(xa + 0.18, rb, width=0.36, label="Rule B (WGA)")
    ax.set_xticks(xa)
    ax.set_xticklabels(arms)
    ax.set_ylabel("Test WGA (%)")
    ax.set_title("Rule A vs Rule B Selection at 5%")
    ax.legend()
    out6 = fig_dir / "fig6_rule_a_vs_rule_b_5pct.png"
    fig.tight_layout()
    fig.savefig(out6, dpi=150)
    plt.close(fig)
    generated.append(str(out6))

    # Fig 7: Exploratory representation drift
    if drift_rows:
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        arm_means = []
        for arm in arms:
            vals = [float(r["overall"]) for r in drift_rows if r["arm"] == arm]
            arm_means.append(float(np.mean(vals)) if vals else 0.0)
        ax.bar(arms, arm_means)
        ax.set_ylabel("Mean cosine distance (1 - cos)")
        ax.set_title("Exploratory Representation Drift by Arm (DFR Half)")
        out7 = fig_dir / "fig7_exploratory_drift.png"
        fig.tight_layout()
        fig.savefig(out7, dpi=150)
        plt.close(fig)
        generated.append(str(out7))

    return generated


def run_analysis(
    repo_root: str | Path,
    cfg: AllConfigs,
    *,
    resamples: int | None = None,
) -> dict[str, Any]:
    """Generate bootstrap intervals, Section 12.1 tables, figures, and final report."""
    root = Path(repo_root).resolve()
    work_root = Path(cfg.paths["work_root"])
    audit = AccessAudit(work_root / "access_audit.jsonl")
    ReleaseGate.verify_and_issue(root / "release" / "protocol_freeze.json", audit)

    preds = _load_predictions(root, cfg)

    ceiling_triggered = False
    pilot_path = work_root / "pilot" / "pilot_report.json"
    if pilot_path.is_file():
        ceiling_triggered = bool(
            json.loads(pilot_path.read_text(encoding="utf-8"))
            .get("ceiling_risk", {})
            .get("triggered", False)
        )

    n_resamples = int(resamples or cfg.bootstrap["resamples"])
    boot_res = run_hierarchical_bootstrap(
        preds,
        resamples=n_resamples,
        rng_seed=int(cfg.bootstrap["rng_seed"]),
        contrasts_cfg=cfg.contrasts,
        ceiling_triggered=ceiling_triggered,
    )

    analysis_dir = root / "analysis"
    tables_dir = analysis_dir / "tables"
    json_dir = analysis_dir / "json"
    reports_dir = analysis_dir / "reports"
    fig_dir = analysis_dir / "figures"

    # Table 3 & Table 4: Core Rule B test metrics + DFR/s-DFR
    core_rows = []
    for arm in cfg.protocol["arms"]:
        for lvl in (100, 25, 10, 5):
            kh = boot_res["cells"][f"core__{arm}__level_{lvl:03d}__rule_b__head"]
            kd = boot_res["cells"][f"core__{arm}__level_{lvl:03d}__rule_b__dfr"]
            ks = boot_res["cells"][f"core__{arm}__level_{lvl:03d}__rule_b__sdfr"]
            core_rows.append({
                "arm": arm,
                "level_pct": lvl,
                "acc_0_0": f"{kh['per_group_mean']['0,0']*100:.2f}",
                "acc_0_1": f"{kh['per_group_mean']['0,1']*100:.2f}",
                "acc_1_0": f"{kh['per_group_mean']['1,0']*100:.2f}",
                "acc_1_1": f"{kh['per_group_mean']['1,1']*100:.2f}",
                "wga_pp": f"{kh['wga_mean']*100:.2f}",
                "tdwa_pp": f"{kh['tdwa_mean']*100:.2f}",
                "pooled_pp": f"{kh['pooled_mean']*100:.2f}",
                "gap_pp": f"{kh['gap_mean']*100:.2f}",
                "dfr_wga_pp": f"{kd['wga_mean']*100:.2f}",
                "recovery_gap_pp": f"{(kd['wga_mean'] - kh['wga_mean'])*100:.2f}",
                "sdfr_wga_pp": f"{ks['wga_mean']*100:.2f}",
            })
    _write_csv(tables_dir / "core_rule_b_metrics.csv", list(core_rows[0].keys()), core_rows)

    # Sensitivity table
    sens_rows = []
    for arm in cfg.protocol["arms"]:
        for lvl in (100, 5):
            kh = boot_res["cells"][f"sensitivity__{arm}__level_{lvl:03d}__rule_b__head"]
            kd = boot_res["cells"][f"sensitivity__{arm}__level_{lvl:03d}__rule_b__dfr"]
            sens_rows.append({
                "arm": arm,
                "level_pct": lvl,
                "wga_pp": f"{kh['wga_mean']*100:.2f}",
                "tdwa_pp": f"{kh['tdwa_mean']*100:.2f}",
                "dfr_wga_pp": f"{kd['wga_mean']*100:.2f}",
                "recovery_gap_pp": f"{(kd['wga_mean'] - kh['wga_mean'])*100:.2f}",
            })
    _write_csv(tables_dir / "sensitivity_rule_b_metrics.csv", list(sens_rows[0].keys()), sens_rows)

    # Contrasts table
    contrast_rows = []
    for key in ("H1a", "H2a", "H2b"):
        if key in boot_res["contrasts"]:
            c = boot_res["contrasts"][key]
            contrast_rows.append({
                "id": key,
                "family": c["family"],
                "contrast": c["name"],
                "mean_pp": f"{c['mean_pp']:.2f}",
                "sd_pp": f"{c['sd_pp']:.2f}",
                "ci_pct": f"{c['confidence_level']*100:.2f}%",
                "ci_low_pp": f"{c['ci_low_pp']:.2f}",
                "ci_high_pp": f"{c['ci_high_pp']:.2f}",
                "decision": c["decision_vs_delta_5pp"],
            })
    for key in ("H1b", "H3", "H4"):
        for idx, c in enumerate(boot_res["contrasts"].get(key, []), start=1):
            contrast_rows.append({
                "id": f"{key}_{idx}",
                "family": c["family"],
                "contrast": c["name"],
                "mean_pp": f"{c['mean_pp']:.2f}",
                "sd_pp": f"{c['sd_pp']:.2f}",
                "ci_pct": f"{c['confidence_level']*100:.2f}%",
                "ci_low_pp": f"{c['ci_low_pp']:.2f}",
                "ci_high_pp": f"{c['ci_high_pp']:.2f}",
                "decision": c["decision_vs_delta_5pp"],
            })
    _write_csv(tables_dir / "contrasts_summary.csv", list(contrast_rows[0].keys()), contrast_rows)

    # Exploratory drift table (if stage 7 diagnostics exist)
    drift_rows: list[dict[str, Any]] = []
    diag_dir = work_root / "diagnostics"
    if diag_dir.is_dir():
        from ..identifiers import parse_run_id
        for dp in sorted(diag_dir.glob("*__diagnostics.json")):
            d = json.loads(dp.read_text(encoding="utf-8"))
            rid = d.get("run_id") or dp.name.removesuffix("__diagnostics.json")
            parsed = parse_run_id(rid)
            dr = d.get("drift_rule_b", {})
            drift_rows.append({
                "run_id": rid,
                "block": d.get("block", parsed["block"]),
                "arm": d.get("arm", parsed["arm"]),
                "level_pct": d.get("level_pct", parsed["level_pct"]),
                "replicate": d.get("replicate", parsed.get("replicate")),
                "overall": dr.get("overall", 0.0),
                "g00": dr.get("per_group", {}).get("0,0"),
                "g01": dr.get("per_group", {}).get("0,1"),
                "g10": dr.get("per_group", {}).get("1,0"),
                "g11": dr.get("per_group", {}).get("1,1"),
            })
        if drift_rows:
            _write_csv(tables_dir / "exploratory_drift.csv", list(drift_rows[0].keys()), drift_rows)

    figures = _generate_figures(fig_dir, boot_res, drift_rows)

    # Frozen learning rates & ledger summary
    frozen_lr_path = _ledger_path_of(root, cfg).parent / "frozen_learning_rates.json"
    frozen_lrs = json.loads(frozen_lr_path.read_text(encoding="utf-8")) if frozen_lr_path.is_file() else {}
    ledger_counts = ExecutionLedger.load(_ledger_path_of(root, cfg)).counts()

    summary = {
        "schema_version": "1.0",
        "bootstrap": boot_res,
        "frozen_learning_rates": frozen_lrs.get("frozen_learning_rates"),
        "ledger_counts": ledger_counts,
        "tables": [
            str(tables_dir / "core_rule_b_metrics.csv"),
            str(tables_dir / "sensitivity_rule_b_metrics.csv"),
            str(tables_dir / "contrasts_summary.csv"),
        ],
        "figures": figures,
    }
    atomic_write_json(json_dir / "analysis_summary.json", summary)

    md_lines = [
        "# Final Analysis Report — Adaptation Under Minority-Group Reduction",
        "",
        f"- **Bootstrap resamples:** {n_resamples} (seed `{cfg.bootstrap['rng_seed']}`)",
        f"- **Completed verified runs:** {ledger_counts.get('completed_verified')}/174",
        f"- **Ceiling-risk triggered:** {ceiling_triggered}",
        "",
        "## Pre-Specified Contrasts (Delta = +5.0 pp)",
        "",
        "| ID | Contrast | Mean (pp) | SD (pp) | Adjusted CI | Decision |",
        "|---|---|---:|---:|---|---|",
    ]
    for r in contrast_rows:
        md_lines.append(
            f"| {r['id']} | {r['contrast']} | {r['mean_pp']} | {r['sd_pp']} | "
            f"{r['ci_pct']} [{r['ci_low_pp']}, {r['ci_high_pp']}] | {r['decision']} |"
        )
    md_lines.extend([
        "",
        "## Mandatory Limitations (Phase 3 Section 12.3)",
        "- One benchmark (Waterbirds) and one backbone (CLIP ViT-B/16) limit external validity.",
        "- Scarcity intervention jointly reduces minority counts and strengthens training class-background correlation.",
        "- At 5%, minority groups contain only 9 and 3 training images across 5 paired replicates.",
        "- DFR uses a 66-per-group held-out validation set (598 images) and measures diagnostic recoverability, not training-only performance.",
        "- s-DFR measures linear background recoverability, not causal reliance by the bird classifier.",
        "- The pinned Hugging Face conversion (`grodino/waterbirds`) is not byte-verified against the original Stanford archive.",
        "- Possible overlap between CLIP pretraining data and CUB/Places sources cannot be ruled out.",
    ])
    report_path = reports_dir / "final_report.md"
    atomic_write_text(report_path, "\n".join(md_lines) + "\n")

    return {
        "stage": 9,
        "report_path": str(report_path),
        "summary_path": str(json_dir / "analysis_summary.json"),
        "tables": summary["tables"],
        "figures": figures,
        "contrasts": boot_res["contrasts"],
    }
