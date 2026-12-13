#!/usr/bin/env python3
"""One-Command Full Reproduction Script (`run_all.py`).

Recreates all 146 benchmarked food representation configurations, statistical
tests, ablation studies, OOV generalization benchmarks, confidence-gated taste
weighting, strictly inductive CV checks, targeted metabolomics panels,
50-subsample clustering stability, and 199-permutation frequency-stratified
tests from scratch:

    python run_all.py --workers 6

To train and validate individual model configurations interactively, see
`run_model.py`.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from pathlib import Path

# Single-threaded BLAS before NumPy/SciPy imports
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd

from food_embeddings.ablation_pipeline import (
    discover_all_cached_embedding_paths,
    evaluate_phase3_probes_and_retrieval,
    run_cohort_sensitivity_check,
    run_density_subsampled_control,
)
from food_embeddings.ablations_and_controls import (
    PHASE3_DIR,
    build_annotation_density_1d,
    build_lowdim_tfidf_boundary_models,
    build_nontaste_4view_controls,
    ensure_phase3_dirs,
    run_all_loo_ablations_and_temp_audit,
    run_interview_jaccard_audit,
)
from food_embeddings.audits_and_master import (
    build_master_146_configs_table,
    run_attention_reranking_audit,
    run_cbow_audit,
    run_missing_stability_and_density_floor,
    run_oov_fusion_and_overlap_audit,
)
from food_embeddings.bayesian_stats_and_ami import (
    run_all_ami_clustering,
    run_nadeau_bengio_suite,
)
from food_embeddings.confidence_gating import KBS_DIR, ensure_kbs_dirs, run_conf_gate_suite
from food_embeddings.core_pipeline import run_full_suite
from food_embeddings.data import load_dataset
from food_embeddings.diagnostics import (
    export_primary_nogate_biomarkers,
    export_updated_ami_by_k,
    run_bootstrap_cis_and_paired_diffs,
    run_cluster_size_audit_k30,
    run_planned_14_contrasts,
)
from food_embeddings.encoders import get_chemberta_embeddings, get_molformer_embeddings
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_CACHE_DIR,
    FINAL_REV_DIR,
    build_morgan_food_embeddings,
    build_sparse_4view_nontaste_controls,
    ensure_final_rev_dirs,
    evaluate_final_rev_controls,
    extract_morgan_ecfp4,
)
from food_embeddings.idf_and_transformer import compute_smooth_idf, ensure_phase2_5_dirs
from food_embeddings.idf_pipeline import (
    build_all_phase2_5_representations,
    evaluate_and_merge_phase2_5,
)
from food_embeddings.inductive_and_panels import (
    run_inductive_vs_transductive_cv,
    run_targeted_panel_controls,
)
from food_embeddings.inductive_extended import (
    run_inductive_extended_suite,
    run_nmf_convergence_diagnostic,
)
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_CACHE_DIR,
    OPT_A_DIR,
    build_bipartite_graph_baselines,
    build_nmf_baselines,
    build_rdkit2d_food_embeddings,
    ensure_opt_a_dirs,
    evaluate_block1_baselines,
    extract_rdkit2d_descriptors,
    run_annotation_density_audit,
    run_rdkit2d_oov_and_density,
)
from food_embeddings.oov import run_oov_stress_test
from food_embeddings.oov_and_density import (
    run_extended_density_capped_control,
    run_extended_oov_and_symmetric_diagnostic,
)
from food_embeddings.permutation_test import (
    AUDIT_DIR,
    ensure_audit_dirs,
    run_frequency_stratified_permutation_tests,
)
from food_embeddings.runtime_benchmark import run_computational_cost_benchmark
from food_embeddings.stability_and_panels import (
    run_oov_kbs_closing,
    run_stability_extended,
    run_targeted_panels_extended,
)
from food_embeddings.stability_and_runtime import (
    run_exact_runtime_and_virtuous_audit,
    run_subsampling_clustering_stability,
)
from food_embeddings.transformer_controls import run_mvc_controls_and_ksweep_suite
from food_embeddings.utils import DEFAULT_SEEDS, RESULTS_DIR, ensure_dirs, set_global_seed, setup_logging

logger = logging.getLogger("run_all")

ALL_STEPS = (
    "core_benchmark",
    "idf_and_mvc",
    "ablations_oov_stats",
    "controls_diagnostics",
    "baselines_mvc_panels",
    "confidence_gating_inductive",
    "permutation_and_audits",
    "collect_tables",
)

FINAL_TABLES_MAP: dict[str, Path] = {
    "master_all_146_configs.csv": AUDIT_DIR / "master_all_146_configs.csv",
    "planned_contrasts_stats.csv": FINAL_REV_DIR / "planned_contrasts_stats.csv",
    "bootstrap_ci_clustering_retrieval.csv": FINAL_REV_DIR / "bootstrap_ci_clustering_retrieval.csv",
    "bootstrap_paired_diffs.csv": FINAL_REV_DIR / "bootstrap_paired_diffs.csv",
    "cluster_size_audit_k30.csv": FINAL_REV_DIR / "cluster_size_audit_k30.csv",
    "clustering_ami_by_k_updated.csv": FINAL_REV_DIR / "clustering_ami_by_k_updated.csv",
    "top_attended_compounds_primary_nogate.csv": FINAL_REV_DIR / "top_attended_compounds_primary_nogate.csv",
    "annotation_density_audit.csv": OPT_A_DIR / "annotation_density_audit.csv",
    "baselines_opt_a_summary.csv": OPT_A_DIR / "baselines_opt_a_summary.csv",
    "rdkit2d_oov_and_density.csv": OPT_A_DIR / "rdkit2d_oov_and_density.csv",
    "mvc_controls_summary.csv": OPT_A_DIR / "mvc_controls_summary.csv",
    "mvc_controls_stats.csv": OPT_A_DIR / "mvc_controls_stats.csv",
    "inductive_vs_transductive_cv.csv": OPT_A_DIR / "inductive_vs_transductive_cv.csv",
    "exact_runtime_opt_a.csv": OPT_A_DIR / "exact_runtime_opt_a.csv",
    "virtuous_confidence_audit.csv": OPT_A_DIR / "virtuous_confidence_audit.csv",
    "conf_gate_summary.csv": KBS_DIR / "conf_gate_summary.csv",
    "conf_gate_stats.csv": KBS_DIR / "conf_gate_stats.csv",
    "biomarker_artifact_comparison.csv": KBS_DIR / "biomarker_artifact_comparison.csv",
    "top_attended_conf_gate.csv": KBS_DIR / "top_attended_conf_gate.csv",
    "nmf_inductive_diagnostic.csv": KBS_DIR / "nmf_inductive_diagnostic.csv",
    "inductive_extended_summary.csv": KBS_DIR / "inductive_extended_summary.csv",
    "stability_extended_summary.csv": KBS_DIR / "stability_extended_summary.csv",
    "stability_extended_paired.csv": KBS_DIR / "stability_extended_paired.csv",
    "targeted_panels_extended.csv": KBS_DIR / "targeted_panels_extended.csv",
    "targeted_panels_stats.csv": KBS_DIR / "targeted_panels_stats.csv",
    "oov_extended_summary.csv": FINAL_REV_DIR / "oov_extended_summary.csv",
    "oov_kbs_closing.csv": KBS_DIR / "oov_kbs_closing.csv",
    "oov_fusion_and_overlap_audit.csv": AUDIT_DIR / "oov_fusion_and_overlap_audit.csv",
    "dup_noniso_groups.csv": AUDIT_DIR / "dup_noniso_groups.csv",
    "perm_strata_summary.csv": AUDIT_DIR / "perm_strata_summary.csv",
    "perm_test_summary.csv": AUDIT_DIR / "perm_test_summary.csv",
    "missing_stability_paired.csv": AUDIT_DIR / "missing_stability_paired.csv",
    "subsample_density1d_euclidean.csv": AUDIT_DIR / "subsample_density1d_euclidean.csv",
    "partition_stability_pairwise.csv": AUDIT_DIR / "partition_stability_pairwise.csv",
    "cbow_audit.csv": AUDIT_DIR / "cbow_audit.csv",
    "attention_reranking_audit.csv": AUDIT_DIR / "attention_reranking_audit.csv",
    "cohort_sensitivity.csv": PHASE3_DIR / "cohort_sensitivity.csv",
    "interview_jaccard_audit.csv": PHASE3_DIR / "interview_jaccard_audit.csv",
    "attention_temp_audit.csv": PHASE3_DIR / "attention_temp_audit.csv",
}


def collect_final_tables(out_dir: Path = RESULTS_DIR / "final_tables") -> int:
    """Copy all available publication-ready summary CSVs into `results/final_tables/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for dst_name, src_path in FINAL_TABLES_MAP.items():
        if src_path.exists():
            shutil.copy2(src_path, out_dir / dst_name)
            copied += 1
    logger.info("Collected %d / %d final summary tables into %s", copied, len(FINAL_TABLES_MAP), out_dir)
    return copied


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recreate all 146 model configurations and audit tables end-to-end."
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=list(ALL_STEPS),
        default=list(ALL_STEPS),
        help="Pipeline stages to execute in dependency order (default: all 8 stages).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel CPU workers (<= 6 recommended on 16 GB RAM machines; default: 6).",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Transformer training epochs (default: 100).")
    parser.add_argument("--cbow-epochs", type=int, default=20, help="Gensim CBOW epochs (default: 20).")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples (default: 1000).")
    parser.add_argument("--n-perms", type=int, default=199, help="Permutations per test (default: 199).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate canonical input files, imports, and step order without running training.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    setup_logging()
    set_global_seed(42)

    t_global = time.perf_counter()
    logger.info("=" * 76)
    logger.info("Full Reproduction Suite | steps=%s | workers=%d", args.steps, args.workers)
    logger.info("=" * 76)

    ds = load_dataset()
    idf, idf_z, _ = compute_smooth_idf(ds.presence_csr)
    logger.info(
        "Dataset validated: N=%d foods, V=%d active compounds, C=%d classes.",
        ds.n_foods, ds.n_compounds, ds.n_classes,
    )

    if args.dry_run:
        logger.info("Dry-run check passed. Execution order: %s", " -> ".join(args.steps))
        return

    ensure_dirs()

    chem_emb = None
    molf_emb = None
    morgan_fp = None
    rdkit2d = None
    rdkit2d_meta = None

    def get_chem():
        nonlocal chem_emb
        if chem_emb is None:
            chem_emb = get_chemberta_embeddings(ds, use_cache=True)
        return chem_emb

    def get_molf():
        nonlocal molf_emb
        if molf_emb is None:
            molf_emb = get_molformer_embeddings(ds, use_cache=True)
        return molf_emb

    def get_morgan():
        nonlocal morgan_fp
        if morgan_fp is None:
            ensure_final_rev_dirs()
            morgan_fp = extract_morgan_ecfp4(
                ds.parent_smiles,
                radius=2,
                fp_size=2048,
                cache_path=FINAL_REV_CACHE_DIR / "morgan_ecfp4_2048.npy",
            )
        return morgan_fp

    def get_rdkit2d():
        nonlocal rdkit2d, rdkit2d_meta
        if rdkit2d is None or rdkit2d_meta is None:
            ensure_opt_a_dirs()
            rdkit2d, rdkit2d_meta = extract_rdkit2d_descriptors(
                ds.parent_smiles,
                n_workers=args.workers,
            )
        return rdkit2d, rdkit2d_meta

    for step in args.steps:
        t_step = time.perf_counter()
        logger.info("-" * 76)
        logger.info("STAGE [%s] starting...", step)
        logger.info("-" * 76)

        if step == "core_benchmark":
            run_full_suite(
                seed=42,
                cbow_epochs=args.cbow_epochs,
                transformer_epochs=args.epochs,
                cbow_threads=args.workers,
                eval_workers=args.workers,
            )

        elif step == "idf_and_mvc":
            ensure_phase2_5_dirs()
            get_chem()
            get_molf()
            build_all_phase2_5_representations(epochs=args.epochs, batch_size=64)
            evaluate_and_merge_phase2_5(eval_workers=args.workers)

        elif step == "ablations_oov_stats":
            ensure_phase3_dirs()
            c_emb, m_emb = get_chem(), get_molf()
            run_interview_jaccard_audit(ds, idf, K=64)
            build_lowdim_tfidf_boundary_models(ds, idf, dims=(30, 50, 75), seed=42, save_cache=True)
            build_annotation_density_1d(ds, seed=42, save_cache=True)
            build_nontaste_4view_controls(ds, m_emb, idf, seeds=DEFAULT_SEEDS, save_cache=True)
            run_all_loo_ablations_and_temp_audit(
                dataset=ds,
                molformer_emb=m_emb,
                chemberta_emb=c_emb,
                idf=idf,
                idf_z=idf_z,
                seeds=DEFAULT_SEEDS,
                epochs=args.epochs,
                batch_size=64,
                save_cache=True,
            )
            df_p_all, _ = evaluate_phase3_probes_and_retrieval(ds, n_workers=args.workers)
            run_nadeau_bengio_suite(df_p_all)
            all_paths = discover_all_cached_embedding_paths()
            run_all_ami_clustering(all_paths, ds, k_values=(10, 15, 20, 25, 30, 35), n_workers=args.workers)
            run_oov_stress_test(
                dataset=ds,
                molformer_emb=m_emb,
                oov_seeds=DEFAULT_SEEDS,
                holdout_fracs=(0.0, 0.25, 0.50, 0.75),
                epochs=args.epochs,
                batch_size=64,
                n_splits=3,
                n_repeats=5,
                n_workers=args.workers,
            )
            run_density_subsampled_control(
                dataset=ds,
                molformer_emb=m_emb,
                sub_seeds=DEFAULT_SEEDS,
                max_compounds=200,
                epochs=args.epochs,
                n_workers=args.workers,
            )
            run_cohort_sensitivity_check(ds, n_workers=args.workers)

        elif step == "controls_diagnostics":
            ensure_final_rev_dirs()
            c_emb, m_emb, morg = get_chem(), get_molf(), get_morgan()
            build_morgan_food_embeddings(ds, morg, idf, seed=42, save_cache=True)
            build_sparse_4view_nontaste_controls(ds, idf, seeds=DEFAULT_SEEDS, dims=(75, 100), save_cache=True)
            evaluate_final_rev_controls(ds, n_workers=args.workers)
            export_primary_nogate_biomarkers(ds, m_emb, idf, idf_z, epochs=args.epochs, batch_size=64, seed=42)
            run_cluster_size_audit_k30(ds)
            df_merged_probes = pd.concat(
                [pd.read_csv(PHASE3_DIR / "probes_summary_all.csv"), pd.read_csv(FINAL_REV_DIR / "probes_final_rev.csv")],
                ignore_index=True,
            )
            run_planned_14_contrasts(df_merged_probes)
            run_bootstrap_cis_and_paired_diffs(ds, n_boot=args.n_boot, seed=42)
            export_updated_ami_by_k()
            run_extended_oov_and_symmetric_diagnostic(
                dataset=ds,
                molformer_emb=m_emb,
                morgan_fp=morg,
                oov_seeds=DEFAULT_SEEDS,
                holdout_fracs=(0.0, 0.25, 0.50, 0.75),
                n_splits=3,
                n_repeats=5,
                n_workers=args.workers,
            )
            run_extended_density_capped_control(
                dataset=ds,
                molformer_emb=m_emb,
                morgan_fp=morg,
                sub_seeds=DEFAULT_SEEDS,
                max_compounds=200,
                n_workers=args.workers,
            )
            run_computational_cost_benchmark(
                dataset=ds,
                chemberta_emb=c_emb,
                molformer_emb=m_emb,
                idf=idf,
                idf_z=idf_z,
            )

        elif step == "baselines_mvc_panels":
            ensure_opt_a_dirs()
            m_emb, morg = get_molf(), get_morgan()
            r2d, r2d_meta = get_rdkit2d()
            run_annotation_density_audit(ds)
            nmf_dict = build_nmf_baselines(ds, idf, dims=(75, 100), seed=42, save_cache=True)
            r2d_dict = build_rdkit2d_food_embeddings(ds, r2d, idf, seed=42, save_cache=True)
            bip_dict = build_bipartite_graph_baselines(ds, idf, m_emb, gae_seeds=DEFAULT_SEEDS, save_cache=True)
            model_keys = list(nmf_dict.keys()) + list(r2d_dict.keys()) + list(bip_dict.keys())
            evaluate_block1_baselines(ds, model_keys, n_workers=args.workers)
            run_rdkit2d_oov_and_density(ds, r2d, seeds=DEFAULT_SEEDS)
            run_mvc_controls_and_ksweep_suite(ds, m_emb, idf, idf_z, n_workers=args.workers, epochs=args.epochs)
            run_inductive_vs_transductive_cv(ds, m_emb, morg, n_workers=args.workers)
            run_targeted_panel_controls(ds, m_emb, morg, epochs=args.epochs, n_workers=args.workers)
            run_subsampling_clustering_stability(ds, n_workers=args.workers)
            run_exact_runtime_and_virtuous_audit(ds, idf, r2d, r2d_meta)

        elif step == "confidence_gating_inductive":
            ensure_kbs_dirs()
            m_emb = get_molf()
            get_rdkit2d()
            run_conf_gate_suite(ds, m_emb, idf, idf_z, epochs=args.epochs, n_workers=args.workers)
            run_nmf_convergence_diagnostic(ds, n_folds=5, max_iters=(500, 1000), n_workers=min(5, args.workers))
            run_inductive_extended_suite(
                ds,
                m_emb,
                rdkit2d_path=OPT_A_CACHE_DIR / "rdkit2d_desc.npy",
                n_workers=args.workers,
                mvc_epochs=args.epochs,
                taste_nmf_max_iter=300,
            )
            run_stability_extended(ds, n_subsamples=50, frac=0.85, n_workers=args.workers)
            run_targeted_panels_extended(ds, m_emb, n_workers=args.workers)
            run_oov_kbs_closing(ds, m_emb, n_workers=args.workers)

        elif step == "permutation_and_audits":
            ensure_audit_dirs()
            m_emb = get_molf()
            run_frequency_stratified_permutation_tests(ds, idf, n_perms=args.n_perms, n_workers=args.workers)
            run_missing_stability_and_density_floor(ds, n_subsamples=50, frac=0.85, n_workers=args.workers)
            run_cbow_audit(ds)
            run_attention_reranking_audit(ds, m_emb, idf, idf_z, epochs=args.epochs)
            run_oov_fusion_and_overlap_audit(ds, m_emb)
            build_master_146_configs_table()

        elif step == "collect_tables":
            collect_final_tables()

        logger.info("STAGE [%s] completed in %.1fs.", step, time.perf_counter() - t_step)

    logger.info("=" * 76)
    logger.info("Full reproduction suite finished in %.1fs.", time.perf_counter() - t_global)
    logger.info("=" * 76)


if __name__ == "__main__":
    main(sys.argv[1:])
