"""Stage 9 paired two-stage hierarchical percentile bootstrap (Phase 3 Section 9.3)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .. import constants
from ..metrics.classification import GROUP_ORDER

_GROUP_KEY = {
    "0,0": "landbird_on_land",
    "0,1": "landbird_on_water",
    "1,0": "waterbird_on_land",
    "1,1": "waterbird_on_water",
}

DELTA_PP = 5.0
DELTA = 0.05  # 5 percentage points in [0, 1] accuracy units


def classify_interval_vs_delta(
    ci_low: float, ci_high: float, delta: float = DELTA
) -> str:
    """Apply Phase 3 Section 9.2 common decision rule relative to +5 pp."""
    if ci_low > delta:
        return "consistent_with_exceeding_benchmark_not_confirmation"
    if ci_high < delta:
        return "benchmark_not_supported_not_proof_of_zero"
    return "unresolved_relative_to_benchmark"


def _percentile_ci(samples: np.ndarray, confidence_level: float) -> tuple[float, float]:
    alpha = 1.0 - float(confidence_level)
    lo = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def _build_group_correct_vectors(
    predictions: dict[tuple[str, str, int, int], dict[str, np.ndarray]],
    groups_arr: np.ndarray,
    y_arr: np.ndarray,
    a_arr: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[tuple, dict[str, np.ndarray]]]:
    """Extract per-group binary correctness vectors (5 x n_g) for fast bootstrap."""
    group_indices = {g: np.where(groups_arr == g)[0] for g in GROUP_ORDER}
    # Keys: (block, arm, level_pct, rule, head_or_dfr_or_sdfr) -> {group: (5, n_g) float32}
    vectors: dict[tuple, dict[str, np.ndarray]] = {}

    combos = {(blk, arm, lvl) for (blk, arm, lvl, _rep) in predictions}
    for blk, arm, lvl in sorted(combos):
        for rule, col_specs in (
            ("rule_a", (("head", "pred_rule_a", y_arr), ("dfr", "dfr_pred_rule_a", y_arr))),
            (
                "rule_b",
                (
                    ("head", "pred_rule_b", y_arr),
                    ("dfr", "dfr_pred_rule_b", y_arr),
                    ("sdfr", "sdfr_pred_rule_b", a_arr),
                ),
            ),
        ):
            for metric_kind, col_name, target_arr in col_specs:
                per_g: dict[str, np.ndarray] = {}
                for g, g_idx in group_indices.items():
                    reps = []
                    for rep in range(1, 6):
                        rec = predictions[(blk, arm, lvl, rep)]
                        pred = rec[col_name][g_idx]
                        reps.append((pred == target_arr[g_idx]).astype(np.float32))
                    per_g[g] = np.stack(reps, axis=0)  # shape (5, n_g)
                vectors[(blk, arm, lvl, rule, metric_kind)] = per_g
    return group_indices, vectors


def _metrics_from_group_accs(
    g_accs: dict[str, np.ndarray],
    group_sizes: dict[str, int],
) -> dict[str, np.ndarray]:
    """Compute (B, 5) WGA, TDWA, pooled, gap from {group: (B, 5)} accuracies."""
    stacked = np.stack([g_accs[g] for g in GROUP_ORDER], axis=0)  # (4, B, 5)
    wga = stacked.min(axis=0)
    gap = stacked.max(axis=0) - wga
    weights = constants.PROTOCOL_LOCKED["tdwa_weights"]
    tdwa = sum(g_accs[g] * float(weights[_GROUP_KEY[g]]) for g in GROUP_ORDER)
    total_n = sum(group_sizes[g] for g in GROUP_ORDER)
    pooled = sum(g_accs[g] * float(group_sizes[g]) for g in GROUP_ORDER) / float(total_n)
    return {"wga": wga, "tdwa": tdwa, "pooled": pooled, "gap": gap}


def run_hierarchical_bootstrap(
    predictions: dict[tuple[str, str, int, int], dict[str, np.ndarray]],
    *,
    resamples: int = 10000,
    rng_seed: int = 20261212,
    contrasts_cfg: dict[str, Any] | None = None,
    ceiling_triggered: bool = False,
) -> dict[str, Any]:
    """Run paired two-stage hierarchical bootstrap over saved test predictions."""
    if not predictions:
        raise ValueError("no predictions provided to hierarchical bootstrap")
    first = next(iter(predictions.values()))
    groups_arr = np.asarray([str(x) for x in first["groups"]])
    y_arr = np.asarray(first["y"], dtype=int)
    a_arr = np.asarray(first["a"], dtype=int)

    group_indices, vectors = _build_group_correct_vectors(
        predictions, groups_arr, y_arr, a_arr
    )
    group_sizes = {g: int(len(idx)) for g, idx in group_indices.items()}

    # Point estimates across the 5 observed replicates (mean and per-replicate).
    obs_metrics: dict[tuple, dict[str, Any]] = {}
    for key, per_g in vectors.items():
        g_rep = {g: per_g[g].mean(axis=1)[None, :] for g in GROUP_ORDER}  # (1, 5)
        agg = _metrics_from_group_accs(g_rep, group_sizes)
        obs_metrics[key] = {
            "per_group_rep": {g: g_rep[g][0].tolist() for g in GROUP_ORDER},
            "per_group_mean": {g: float(g_rep[g][0].mean()) for g in GROUP_ORDER},
            "wga_rep": agg["wga"][0].tolist(),
            "wga_mean": float(agg["wga"][0].mean()),
            "wga_sd": float(agg["wga"][0].std(ddof=1)),
            "tdwa_rep": agg["tdwa"][0].tolist(),
            "tdwa_mean": float(agg["tdwa"][0].mean()),
            "pooled_rep": agg["pooled"][0].tolist(),
            "pooled_mean": float(agg["pooled"][0].mean()),
            "gap_rep": agg["gap"][0].tolist(),
            "gap_mean": float(agg["gap"][0].mean()),
        }

    # Bootstrap resamples (chunked so memory remains small for 10,000 resamples).
    B = int(resamples)
    rng = np.random.Generator(np.random.PCG64(int(rng_seed)))
    outer_draws = rng.integers(0, 5, size=(B, 5))

    # Pre-allocate bootstrap aggregate arrays (shape (B,)) for every key.
    boot_wga: dict[tuple, np.ndarray] = {k: np.empty(B, dtype=np.float64) for k in vectors}
    boot_tdwa: dict[tuple, np.ndarray] = {k: np.empty(B, dtype=np.float64) for k in vectors}
    boot_pooled: dict[tuple, np.ndarray] = {k: np.empty(B, dtype=np.float64) for k in vectors}
    boot_gap: dict[tuple, np.ndarray] = {k: np.empty(B, dtype=np.float64) for k in vectors}
    boot_group: dict[tuple, dict[str, np.ndarray]] = {
        k: {g: np.empty(B, dtype=np.float64) for g in GROUP_ORDER} for k in vectors
    }

    chunk_size = 500
    for start in range(0, B, chunk_size):
        end = min(B, start + chunk_size)
        c = end - start
        rep_draw = outer_draws[start:end]  # (c, 5)
        inner_draws = {
            g: rng.integers(0, group_sizes[g], size=(c, group_sizes[g]))
            for g in GROUP_ORDER
        }
        for key, per_g in vectors.items():
            g_acc_chunk: dict[str, np.ndarray] = {}
            for g in GROUP_ORDER:
                # per_g[g] has shape (5, n_g). Draw inner indices -> (5, c, n_g) -> mean -> (5, c)
                mat = per_g[g]
                idx = inner_draws[g]  # (c, n_g)
                # Compute per-replicate accuracy under the shared inner draw: (c, 5)
                rep_accs = mat[:, idx].mean(axis=2).T  # (c, 5)
                # Resample outer replicates identically across all keys/arms/rules:
                sampled = np.take_along_axis(rep_accs, rep_draw, axis=1)  # (c, 5)
                g_acc_chunk[g] = sampled
                boot_group[key][g][start:end] = sampled.mean(axis=1)
            agg = _metrics_from_group_accs(g_acc_chunk, group_sizes)
            boot_wga[key][start:end] = agg["wga"].mean(axis=1)
            boot_tdwa[key][start:end] = agg["tdwa"].mean(axis=1)
            boot_pooled[key][start:end] = agg["pooled"].mean(axis=1)
            boot_gap[key][start:end] = agg["gap"].mean(axis=1)

    families = (
        contrasts_cfg["families"]
        if contrasts_cfg and "families" in contrasts_cfg
        else {
            "H1a": {"contrasts": 1, "confidence_level": 0.95},
            "H1b": {"contrasts": 5, "confidence_level": 0.99},
            "H2": {"contrasts": 2, "confidence_level": 0.975},
            "H3": {"contrasts": 3, "confidence_level": 0.9833},
            "H4": {"contrasts": 6, "confidence_level": 0.9917},
        }
    )

    def _summarize_contrast(
        *,
        name: str,
        family: str,
        rep_vals: np.ndarray,
        boot_vals: np.ndarray,
        conf: float,
        apply_decision_rule: bool = True,
        downgraded: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        point = float(rep_vals.mean())
        sd = float(rep_vals.std(ddof=1)) if len(rep_vals) > 1 else 0.0
        lo, hi = _percentile_ci(boot_vals, conf)
        out: dict[str, Any] = {
            "name": name,
            "family": family,
            "confidence_level": float(conf),
            "replicate_estimates": [float(v) for v in rep_vals],
            "mean": point,
            "sd": sd,
            "ci_low": lo,
            "ci_high": hi,
            "mean_pp": point * 100.0,
            "sd_pp": sd * 100.0,
            "ci_low_pp": lo * 100.0,
            "ci_high_pp": hi * 100.0,
            "ceiling_downgraded_to_descriptive": bool(downgraded),
        }
        if apply_decision_rule:
            out["decision_vs_delta_5pp"] = classify_interval_vs_delta(lo, hi)
        else:
            out["decision_vs_delta_5pp"] = "secondary_descriptive_no_pass_fail"
        if extra:
            out.update(extra)
        return out

    contrasts_out: dict[str, Any] = {}

    # H1a: DFR_WGA(lora_16) - DFR_WGA(full_ft) at 5%, Rule B
    k_l16_dfr = ("core", "lora_16", 5, "rule_b", "dfr")
    k_ft_dfr = ("core", "full_ft", 5, "rule_b", "dfr")
    if k_l16_dfr in vectors and k_ft_dfr in vectors:
        rep_h1a = np.asarray(obs_metrics[k_l16_dfr]["wga_rep"]) - np.asarray(obs_metrics[k_ft_dfr]["wga_rep"])
        boot_h1a = boot_wga[k_l16_dfr] - boot_wga[k_ft_dfr]
        contrasts_out["H1a"] = _summarize_contrast(
            name="DFR_WGA(lora_16) - DFR_WGA(full_ft) @ 5%",
            family="H1a",
            rep_vals=rep_h1a,
            boot_vals=boot_h1a,
            conf=families["H1a"]["confidence_level"],
            downgraded=ceiling_triggered,
        )

    # H1b: RecoveryGap(arm) = DFR_WGA(arm) - WGA(arm) at 5%, Rule B, per arm
    h1b_list = []
    for arm in constants.PROTOCOL_LOCKED["arms"]:
        kd = ("core", arm, 5, "rule_b", "dfr")
        kh = ("core", arm, 5, "rule_b", "head")
        if kd in vectors and kh in vectors:
            rep_rg = np.asarray(obs_metrics[kd]["wga_rep"]) - np.asarray(obs_metrics[kh]["wga_rep"])
            boot_rg = boot_wga[kd] - boot_wga[kh]
            h1b_list.append(
                _summarize_contrast(
                    name=f"RecoveryGap({arm}) @ 5%",
                    family="H1b",
                    rep_vals=rep_rg,
                    boot_vals=boot_rg,
                    conf=families["H1b"]["confidence_level"],
                    downgraded=ceiling_triggered,
                    extra={"arm": arm},
                )
            )
    contrasts_out["H1b"] = h1b_list

    # H2a & H2b: |M(lora_4) - M(full_ft)| - |M(lora_64) - M(full_ft)| at 5%, Rule B
    for cname, mkind, downgraded in (
        ("H2a", "head", False),
        ("H2b", "dfr", ceiling_triggered),
    ):
        k4 = ("core", "lora_4", 5, "rule_b", mkind)
        k64 = ("core", "lora_64", 5, "rule_b", mkind)
        kft = ("core", "full_ft", 5, "rule_b", mkind)
        if k4 in vectors and k64 in vectors and kft in vectors:
            r4 = np.asarray(obs_metrics[k4]["wga_rep"])
            r64 = np.asarray(obs_metrics[k64]["wga_rep"])
            rft = np.asarray(obs_metrics[kft]["wga_rep"])
            rep_c = np.abs(r4 - rft) - np.abs(r64 - rft)
            boot_c = np.abs(boot_wga[k4] - boot_wga[kft]) - np.abs(boot_wga[k64] - boot_wga[kft])
            baseline_dist = float(np.abs(r4 - rft).mean())
            contrasts_out[cname] = _summarize_contrast(
                name=f"|{mkind.upper()}_WGA(lora_4)-FT| - |{mkind.upper()}_WGA(lora_64)-FT| @ 5%",
                family="H2",
                rep_vals=rep_c,
                boot_vals=boot_c,
                conf=families["H2"]["confidence_level"],
                downgraded=downgraded,
                extra={
                    "rank4_baseline_abs_distance_pp": baseline_dist * 100.0,
                    "inconclusive_rank4_within_5pp": bool(baseline_dist < DELTA),
                    "signed_rank4_minus_ft_pp": float((r4 - rft).mean() * 100.0),
                    "signed_rank64_minus_ft_pp": float((r64 - rft).mean() * 100.0),
                },
            )

    # H3: |gap at 5%| - |gap at 100%| for 3 pairs (Rule B)
    pairs = [
        ("lp_vs_full_ft", "lp", "full_ft"),
        ("lora_16_vs_full_ft", "lora_16", "full_ft"),
        ("lp_vs_lora_16", "lp", "lora_16"),
    ]
    h3_list = []
    for pname, a1, a2 in pairs:
        k1_5 = ("core", a1, 5, "rule_b", "head")
        k2_5 = ("core", a2, 5, "rule_b", "head")
        k1_100 = ("core", a1, 100, "rule_b", "head")
        k2_100 = ("core", a2, 100, "rule_b", "head")
        if all(k in vectors for k in (k1_5, k2_5, k1_100, k2_100)):
            g5_rep = np.asarray(obs_metrics[k1_5]["wga_rep"]) - np.asarray(obs_metrics[k2_5]["wga_rep"])
            g100_rep = np.asarray(obs_metrics[k1_100]["wga_rep"]) - np.asarray(obs_metrics[k2_100]["wga_rep"])
            rep_h3 = np.abs(g5_rep) - np.abs(g100_rep)
            g5_boot = boot_wga[k1_5] - boot_wga[k2_5]
            g100_boot = boot_wga[k1_100] - boot_wga[k2_100]
            boot_h3 = np.abs(g5_boot) - np.abs(g100_boot)
            h3_list.append(
                _summarize_contrast(
                    name=f"|WGA({a1})-WGA({a2}) @ 5%| - |@ 100%|",
                    family="H3",
                    rep_vals=rep_h3,
                    boot_vals=boot_h3,
                    conf=families["H3"]["confidence_level"],
                    extra={
                        "pair": pname,
                        "signed_gap_5pct_pp": float(g5_rep.mean() * 100.0),
                        "signed_gap_100pct_pp": float(g100_rep.mean() * 100.0),
                    },
                )
            )
    contrasts_out["H3"] = h3_list

    # H4: secondary descriptive pairwise WGA gaps under Rule A vs Rule B at 100% & 5%
    h4_list = []
    for lvl in (100, 5):
        for pname, a1, a2 in pairs:
            ka1 = ("core", a1, lvl, "rule_a", "head")
            ka2 = ("core", a2, lvl, "rule_a", "head")
            kb1 = ("core", a1, lvl, "rule_b", "head")
            kb2 = ("core", a2, lvl, "rule_b", "head")
            if all(k in vectors for k in (ka1, ka2, kb1, kb2)):
                gap_a_rep = np.asarray(obs_metrics[ka1]["wga_rep"]) - np.asarray(obs_metrics[ka2]["wga_rep"])
                gap_b_rep = np.asarray(obs_metrics[kb1]["wga_rep"]) - np.asarray(obs_metrics[kb2]["wga_rep"])
                rep_h4 = gap_a_rep - gap_b_rep
                boot_h4 = (boot_wga[ka1] - boot_wga[ka2]) - (boot_wga[kb1] - boot_wga[kb2])
                h4_list.append(
                    _summarize_contrast(
                        name=f"RuleA_gap({a1}-{a2}) - RuleB_gap({a1}-{a2}) @ {lvl}%",
                        family="H4",
                        rep_vals=rep_h4,
                        boot_vals=boot_h4,
                        conf=families["H4"]["confidence_level"],
                        apply_decision_rule=False,
                        extra={
                            "pair": pname,
                            "level_pct": lvl,
                            "rule_a_gap_pp": float(gap_a_rep.mean() * 100.0),
                            "rule_b_gap_pp": float(gap_b_rep.mean() * 100.0),
                        },
                    )
                )
    contrasts_out["H4"] = h4_list

    # Per-cell summary with 95% descriptive bootstrap intervals.
    cell_summaries: dict[str, Any] = {}
    for key in sorted(obs_metrics):
        blk, arm, lvl, rule, mkind = key
        lo_w, hi_w = _percentile_ci(boot_wga[key], 0.95)
        lo_t, hi_t = _percentile_ci(boot_tdwa[key], 0.95)
        lo_p, hi_p = _percentile_ci(boot_pooled[key], 0.95)
        lo_g, hi_g = _percentile_ci(boot_gap[key], 0.95)
        cid = f"{blk}__{arm}__level_{lvl:03d}__{rule}__{mkind}"
        cell_summaries[cid] = {
            **obs_metrics[key],
            "wga_ci95": [lo_w, hi_w],
            "tdwa_ci95": [lo_t, hi_t],
            "pooled_ci95": [lo_p, hi_p],
            "gap_ci95": [lo_g, hi_g],
        }

    return {
        "schema_version": "1.0",
        "resamples": B,
        "rng_seed": int(rng_seed),
        "ceiling_risk_triggered": bool(ceiling_triggered),
        "cells": cell_summaries,
        "contrasts": contrasts_out,
    }
