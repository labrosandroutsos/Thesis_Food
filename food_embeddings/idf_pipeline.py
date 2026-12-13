"""End-to-end orchestrator for Phase 2.5 (strictly separated under `results/phase2_5/`).

Never modifies or overwrites any Phase 2 file in `results/` or `results/cache/`.
Reuses Phase 2 frozen molecular embeddings (`results/cache/mol_embeddings_*.npz`),
Phase 2 `Baseline::TFIDF_SVD_d100` (`results/cache/food_embeddings/`), and Phase 2
evaluation CSVs (`results/*_summary.csv`) strictly in read-only mode.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from food_embeddings.data import load_dataset
from food_embeddings.evaluation import evaluate_all_models
from food_embeddings.encoders import get_chemberta_embeddings, get_molformer_embeddings
from food_embeddings.idf_and_transformer import (
    PHASE2_5_DIR,
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_5_EVAL_PARTS_DIR,
    PHASE2_5_INTERP_DIR,
    build_all_fusion_representations,
    build_idf_mol_baselines,
    build_taste_weighted_tfidf_baselines,
    compute_smooth_idf,
    ensure_phase2_5_dirs,
    load_phase2_5_embedding,
    run_all_mvc_v2_experiments,
)
from food_embeddings.stats import holm_bonferroni
from food_embeddings.utils import (
    CACHE_DIR,
    DEFAULT_SEEDS,
    RESULTS_DIR,
    get_device,
    load_food_embedding,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)

MULTI_REFERENCES = (
    "Baseline::TFIDF_SVD_d100",
    "MolEncoder::MoLFormer_TasteWeightedPool",
    "Transformer::MVC_TasteFormer_v2_d256",
)


def load_all_phase2_5_embeddings(
    expected_food_ids: list[str],
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Load all cached Phase 2.5 food embeddings from `results/phase2_5/cache/food_embeddings/`."""
    loaded: dict[tuple[str, str, int], np.ndarray] = {}
    if not cache_dir.exists():
        return loaded
    for path in sorted(cache_dir.glob("*.npz")):
        stem = path.stem
        parts = stem.split("__")
        if len(parts) != 3 or not parts[2].startswith("seed"):
            continue
        fam, var, seed_str = parts
        seed = int(seed_str[len("seed") :])
        emb, fids = load_phase2_5_embedding(stem, cache_dir=cache_dir)
        assert fids == expected_food_ids, f"food_id alignment mismatch in cached {stem}!"
        loaded[(fam, var, seed)] = emb
    return loaded


def run_multi_reference_stats(
    probes_csv: Path,
    out_json: Path,
    references: tuple[str, ...] = MULTI_REFERENCES,
) -> dict:
    """Run Friedman + Holm-Bonferroni Wilcoxon signed-rank tests against multiple references."""
    df = pd.read_csv(probes_csv)
    df["model_key"] = df["model_family"].astype(str) + "::" + df["variant"].astype(str)

    probe_metric_specs = [
        ("logreg", ("macro_f1", "weighted_f1", "top3_acc")),
        ("knn_cosine_k5", ("macro_f1", "weighted_f1", "top3_acc")),
    ]
    all_metrics = ["macro_f1", "weighted_f1", "top3_acc"]

    agg = df.groupby(["model_key", "probe_type", "fold_id"], as_index=False)[all_metrics].mean()
    all_models = sorted(agg["model_key"].unique().tolist())

    report: dict = {
        "reference_models": list(references),
        "n_models": len(all_models),
        "n_folds": int(agg["fold_id"].nunique()),
        "models": all_models,
        "results": {},
    }

    for probe_type, metrics in probe_metric_specs:
        sub_p = agg[agg["probe_type"] == probe_type]
        if len(sub_p) == 0:
            continue
        report["results"][probe_type] = {}

        for metric in metrics:
            piv = sub_p.pivot(index="fold_id", columns="model_key", values=metric).dropna(axis=1)
            cols = list(piv.columns)
            n_folds = len(piv)

            model_summaries = {
                m: {
                    "mean": float(piv[m].mean()),
                    "std": float(piv[m].std(ddof=1)) if n_folds > 1 else 0.0,
                    "median": float(piv[m].median()),
                }
                for m in cols
            }

            if len(cols) >= 3 and n_folds >= 2:
                stat, p_val = friedmanchisquare(*[piv[m].to_numpy() for m in cols])
                friedman_res = {
                    "chi2": float(stat) if np.isfinite(stat) else None,
                    "p_value": float(p_val) if np.isfinite(p_val) else None,
                    "n_models": len(cols),
                    "n_folds": n_folds,
                }
            else:
                friedman_res = {"chi2": None, "p_value": None, "n_models": len(cols), "n_folds": n_folds}

            pairwise_by_ref: dict[str, dict[str, dict]] = {}
            for ref_key in references:
                if ref_key not in piv.columns:
                    logger.warning("Reference '%s' missing from %s/%s pivot.", ref_key, probe_type, metric)
                    continue
                ref_vals = piv[ref_key].to_numpy()
                raw_pvals: dict[str, float] = {}
                w_stats: dict[str, dict] = {}
                for m in cols:
                    if m == ref_key:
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
                    w_stats[m] = {
                        "statistic": w_stat,
                        "p_raw": w_p,
                        "mean_diff_ref_minus_other": mean_diff,
                        "ref_better": bool(mean_diff > 0),
                    }

                adj_pvals = holm_bonferroni(raw_pvals)
                for m, p_adj in adj_pvals.items():
                    w_stats[m]["p_holm"] = p_adj
                    w_stats[m]["significant_0_05"] = bool(p_adj < 0.05)

                pairwise_by_ref[ref_key] = w_stats

            report["results"][probe_type][metric] = {
                "friedman": friedman_res,
                "model_summaries": model_summaries,
                "pairwise_wilcoxon_by_ref": pairwise_by_ref,
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    logger.info("Saved multi-reference statistical tests to %s", out_json)
    return report


def build_all_phase2_5_representations(
    epochs: int = 100,
    batch_size: int = 64,
    variants_filter: Optional[set[str]] = None,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Generate/load all 45 Phase 2.5 representations into `results/phase2_5/cache/food_embeddings/`."""
    ensure_phase2_5_dirs()
    set_global_seed(42)

    # Guard: ensure frozen molecular embedding caches exist so we never re-run HF inference
    assert (CACHE_DIR / "mol_embeddings_chemberta.npz").exists(), "Missing cached ChemBERTa embeddings!"
    assert (CACHE_DIR / "mol_embeddings_molformer.npz").exists(), "Missing cached MoLFormer embeddings!"

    ds = load_dataset()
    idf, idf_z, _ = compute_smooth_idf(ds.presence_csr)
    logger.info(
        "Computed smooth IDF over N=%d foods, V=%d compounds: min=%.4f, median=%.4f, max=%.4f",
        ds.n_foods,
        ds.n_compounds,
        float(idf.min()),
        float(np.median(idf)),
        float(idf.max()),
    )

    chem_emb = get_chemberta_embeddings(ds, use_cache=True)
    molf_emb = get_molformer_embeddings(ds, use_cache=True)

    all_new: dict[tuple[str, str, int], np.ndarray] = {}

    # Block 1: 11 deterministic models (seed=42)
    logger.info("--- Phase 2.5 Block 1: IDF-Guided Sparse & Non-Parametric Molecular Models (11 models) ---")
    b1_sparse = build_taste_weighted_tfidf_baselines(ds, idf, seed=42, save_cache=True)
    b1_molf = build_idf_mol_baselines(ds, molf_emb, idf, backbone_name="MoLFormer", seed=42, save_cache=True)
    b1_chem = build_idf_mol_baselines(ds, chem_emb, idf, backbone_name="ChemBERTa", seed=42, save_cache=True)
    all_new.update(b1_sparse)
    all_new.update(b1_molf)
    all_new.update(b1_chem)

    # Block 2: 20 MVC-TasteFormer-v2 models (4 variants x 5 seeds, GPU)
    logger.info("--- Phase 2.5 Block 2: MVC-TasteFormer-v2 (4 variants x 5 seeds on %s) ---", get_device())
    b2_tf, _ = run_all_mvc_v2_experiments(
        dataset=ds,
        molformer_emb=molf_emb,
        chemberta_emb=chem_emb,
        idf=idf,
        idf_z=idf_z,
        seeds=DEFAULT_SEEDS,
        epochs=epochs,
        batch_size=batch_size,
        variants_filter=variants_filter,
        save_cache=True,
        cache_dir=PHASE2_5_EMBEDDINGS_DIR,
        interp_out_path=PHASE2_5_INTERP_DIR / "top_attended_compounds_v2.csv",
    )
    all_new.update(b2_tf)

    # Block 3: 14 Unsupervised Fusion models (only when all 5 MVC_TasteFormer_v2_d128 seeds exist)
    mvc_d128_by_seed: dict[int, np.ndarray] = {}
    for s in DEFAULT_SEEDS:
        key = ("Transformer", "MVC_TasteFormer_v2_d128", s)
        stem = f"Transformer__MVC_TasteFormer_v2_d128__seed{s}"
        if key in b2_tf:
            mvc_d128_by_seed[s] = b2_tf[key]
        elif (PHASE2_5_EMBEDDINGS_DIR / f"{stem}.npz").exists():
            emb, fids = load_phase2_5_embedding(stem)
            assert fids == ds.food_ids
            mvc_d128_by_seed[s] = emb

    if len(mvc_d128_by_seed) == len(DEFAULT_SEEDS):
        logger.info("--- Phase 2.5 Block 3: Unsupervised Compositional + Molecular Fusion (14 models) ---")
        tfidf_d100, fids_p2 = load_food_embedding("Baseline__TFIDF_SVD_d100__seed42")
        assert fids_p2 == ds.food_ids, "Phase 2 TFIDF_SVD_d100 food_id alignment mismatch!"

        b3_fusion = build_all_fusion_representations(
            food_ids=ds.food_ids,
            tfidf_svd_d100=tfidf_d100,
            taste_tfidf_svd_d100=b1_sparse[("Baseline", "TasteWeighted_TFIDF_SVD_d100", 42)],
            molformer_idftaste_pca100=b1_molf[("MolEncoder", "MoLFormer_IDFTastePool_PCA100", 42)],
            mvc_v2_d128_by_seed=mvc_d128_by_seed,
            seed_det=42,
            save_cache=True,
        )
        all_new.update(b3_fusion)
    else:
        logger.info("Skipping Block 3 Fusion until all 5 MVC_TasteFormer_v2_d128 seeds are trained.")

    return all_new


def evaluate_and_merge_phase2_5(
    eval_workers: int = 10,
    shard: Optional[str] = None,
    no_merge: bool = False,
) -> None:
    """Evaluate ONLY Phase 2.5 representations (checkpointed in results/phase2_5/cache/eval_parts/)
    and merge with read-only Phase 2 CSVs into `results/phase2_5/*_all.csv` + `stats_tests_all.json`.
    """
    ensure_phase2_5_dirs()
    ds = load_dataset()
    embs = load_all_phase2_5_embeddings(ds.food_ids)
    logger.info("Loaded %d Phase 2.5 food representations.", len(embs))

    if shard:
        idx_str, total_str = shard.split("/")
        shard_idx = int(idx_str) - 1
        shard_total = int(total_str)
        all_keys = list(embs.keys())
        shard_keys = [k for i, k in enumerate(all_keys) if i % shard_total == shard_idx]
        embs = {k: embs[k] for k in shard_keys}
        logger.info("Shard %s selected %d/%d Phase 2.5 representations.", shard, len(embs), len(all_keys))

    df_c_new, df_p_new, df_r_new = evaluate_all_models(
        embeddings_dict=embs,
        dataset=ds,
        results_dir=PHASE2_5_DIR,
        k_values=(10, 15, 20, 25, 30, 35),
        n_splits=3,
        n_repeats=10,
        include_legacy_rbf_diagnostic=False,
        n_workers=eval_workers,
        checkpoint_dir=PHASE2_5_EVAL_PARTS_DIR,
        write_csvs=False,
    )

    if no_merge or shard is not None:
        logger.info("Shard/no-merge mode complete; checkpoints saved under %s", PHASE2_5_EVAL_PARTS_DIR)
        return

    # Save Phase 2.5-only CSVs inside results/phase2_5/
    df_c_new.to_csv(PHASE2_5_DIR / "clustering_summary_phase2_5.csv", index=False)
    df_p_new.to_csv(PHASE2_5_DIR / "probes_summary_phase2_5.csv", index=False)
    df_r_new.to_csv(PHASE2_5_DIR / "retrieval_summary_phase2_5.csv", index=False)
    logger.info(
        "Wrote Phase 2.5-only summaries (clustering=%d, probes=%d, retrieval=%d rows).",
        len(df_c_new),
        len(df_p_new),
        len(df_r_new),
    )

    # Read Phase 2 CSVs strictly READ-ONLY and combine into results/phase2_5/*_all.csv
    df_c_p2 = pd.read_csv(RESULTS_DIR / "clustering_summary.csv")
    df_p_p2 = pd.read_csv(RESULTS_DIR / "probes_summary.csv")
    df_r_p2 = pd.read_csv(RESULTS_DIR / "retrieval_summary.csv")

    df_c_all = pd.concat([df_c_p2, df_c_new], ignore_index=True)
    df_p_all = pd.concat([df_p_p2, df_p_new], ignore_index=True)
    df_r_all = pd.concat([df_r_p2, df_r_new], ignore_index=True)

    df_c_all.to_csv(PHASE2_5_DIR / "clustering_summary_all.csv", index=False)
    df_p_all.to_csv(PHASE2_5_DIR / "probes_summary_all.csv", index=False)
    df_r_all.to_csv(PHASE2_5_DIR / "retrieval_summary_all.csv", index=False)
    logger.info(
        "Wrote combined Phase 2 + Phase 2.5 summaries to %s (clustering=%d, probes=%d, retrieval=%d rows).",
        PHASE2_5_DIR,
        len(df_c_all),
        len(df_p_all),
        len(df_r_all),
    )

    # Multi-reference statistical significance tests
    run_multi_reference_stats(
        probes_csv=PHASE2_5_DIR / "probes_summary_all.csv",
        out_json=PHASE2_5_DIR / "stats_tests_all.json",
        references=MULTI_REFERENCES,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2.5 experiments (isolated in results/phase2_5/).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-workers", type=int, default=10)
    parser.add_argument("--train-only", action="store_true", help="Only build/train & cache Phase 2.5 models.")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate cached Phase 2.5 models & merge.")
    parser.add_argument("--variants", nargs="+", default=None, help="Optional subset of Block 2 variants to train.")
    parser.add_argument("--shard", type=str, default=None, help="Optional shard 'i/M' for chunked evaluation.")
    parser.add_argument("--no-merge", action="store_true", help="Skip final CSV merge & stats.")
    args = parser.parse_args()
    setup_logging()

    t0 = time.perf_counter()
    if not args.eval_only:
        var_set = set(args.variants) if args.variants else None
        build_all_phase2_5_representations(
            epochs=args.epochs,
            batch_size=args.batch_size,
            variants_filter=var_set,
        )
    if not args.train_only:
        evaluate_and_merge_phase2_5(
            eval_workers=args.eval_workers,
            shard=args.shard,
            no_merge=args.no_merge,
        )
    logger.info("Phase 2.5 invocation finished in %.1fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
