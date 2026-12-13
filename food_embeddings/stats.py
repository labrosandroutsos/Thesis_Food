"""Non-parametric statistical significance testing across CV folds.

Computes:
1. Friedman chi-square test across the 30 RepeatedStratifiedKFold splits comparing
   MVC_TasteFormer against all baselines and ablations.
2. Pairwise Wilcoxon signed-rank tests with Holm-Bonferroni family-wise error correction
   comparing the reference model (MVC_TasteFormer_K64) against every baseline & ablation.
Outputs machine-readable `results/stats_tests.json`.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from food_embeddings.utils import RESULTS_DIR, setup_logging

logger = logging.getLogger(__name__)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Apply Holm-Bonferroni step-down adjustment to a dictionary of p-values."""
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = float(running_max)
    return adjusted


def run_statistical_tests(
    probes_csv: Path = RESULTS_DIR / "probes_summary.csv",
    out_json: Path = RESULTS_DIR / "stats_tests.json",
    reference_key: str = "Transformer::MVC_TasteFormer_K64",
    metrics: tuple[str, ...] = ("macro_f1", "weighted_f1", "top3_acc"),
) -> dict:
    """Run Friedman + Holm-adjusted pairwise Wilcoxon signed-rank tests on probes_summary.csv."""
    df = pd.read_csv(probes_csv)
    df["model_key"] = df["model_family"].astype(str) + "::" + df["variant"].astype(str)

    # Aggregate multi-seed runs per (model_key, probe_type, fold_id) so every model has
    # one paired observation per CV split (30 splits for 3x10 RepeatedStratifiedKFold).
    agg = (
        df.groupby(["model_key", "probe_type", "fold_id"], as_index=False)[list(metrics)]
        .mean()
    )

    all_models = sorted(agg["model_key"].unique().tolist())
    if reference_key not in all_models:
        # Fallback to first Transformer model if running a custom subset/smoke test
        tf_models = [m for m in all_models if m.startswith("Transformer::")]
        reference_key = tf_models[0] if tf_models else all_models[0]
        logger.warning("Reference key not found; using '%s' instead.", reference_key)

    report: dict = {
        "reference_model": reference_key,
        "n_models": len(all_models),
        "n_folds": int(agg["fold_id"].nunique()),
        "models": all_models,
        "results": {},
    }

    for probe_type in sorted(agg["probe_type"].unique().tolist()):
        sub_p = agg[agg["probe_type"] == probe_type]
        report["results"][probe_type] = {}

        for metric in metrics:
            piv = sub_p.pivot(index="fold_id", columns="model_key", values=metric).dropna(axis=1)
            cols = list(piv.columns)
            n_folds = len(piv)

            # Summary stats per model
            model_summaries = {
                m: {
                    "mean": float(piv[m].mean()),
                    "std": float(piv[m].std(ddof=1)) if n_folds > 1 else 0.0,
                    "median": float(piv[m].median()),
                }
                for m in cols
            }

            # Friedman test requires >= 3 models and >= 2 folds
            if len(cols) >= 3 and n_folds >= 2:
                stat, p_val = friedmanchisquare(*[piv[m].to_numpy() for m in cols])
                friedman_res = {
                    "chi2": float(stat) if np.isfinite(stat) else None,
                    "p_value": float(p_val) if np.isfinite(p_val) else None,
                    "n_models": len(cols),
                    "n_folds": n_folds,
                }
            else:
                friedman_res = {
                    "chi2": None,
                    "p_value": None,
                    "n_models": len(cols),
                    "n_folds": n_folds,
                }

            # Pairwise Wilcoxon signed-rank tests vs reference_key
            raw_pvals: dict[str, float] = {}
            wilcoxon_stats: dict[str, dict] = {}
            if reference_key in piv.columns:
                ref_vals = piv[reference_key].to_numpy()
                for m in cols:
                    if m == reference_key:
                        continue
                    other_vals = piv[m].to_numpy()
                    diff = ref_vals - other_vals
                    mean_diff = float(diff.mean())
                    if np.allclose(diff, 0.0):
                        w_stat, w_p = 0.0, 1.0
                    else:
                        w_res = wilcoxon(ref_vals, other_vals, zero_method="wilcox", alternative="two-sided")
                        w_stat = float(w_res.statistic)
                        w_p = float(w_res.pvalue)
                    raw_pvals[m] = w_p
                    wilcoxon_stats[m] = {
                        "statistic": w_stat,
                        "p_raw": w_p,
                        "mean_diff_ref_minus_other": mean_diff,
                        "ref_better": bool(mean_diff > 0),
                    }

                adj_pvals = holm_bonferroni(raw_pvals)
                for m, p_adj in adj_pvals.items():
                    wilcoxon_stats[m]["p_holm"] = p_adj
                    wilcoxon_stats[m]["significant_0_05"] = bool(p_adj < 0.05)

            report["results"][probe_type][metric] = {
                "friedman": friedman_res,
                "model_summaries": model_summaries,
                "pairwise_wilcoxon_vs_ref": wilcoxon_stats,
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved statistical test results to %s", out_json)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Friedman and Holm-Wilcoxon tests.")
    parser.add_argument("--probes-csv", type=Path, default=RESULTS_DIR / "probes_summary.csv")
    parser.add_argument("--out-json", type=Path, default=RESULTS_DIR / "stats_tests.json")
    parser.add_argument("--reference", type=str, default="Transformer::MVC_TasteFormer_K64")
    args = parser.parse_args()
    setup_logging()
    run_statistical_tests(args.probes_csv, args.out_json, reference_key=args.reference)


if __name__ == "__main__":
    main()
