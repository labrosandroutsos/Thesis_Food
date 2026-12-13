"""End-to-end orchestrator for the Phase 2 Q1 experimental suite.

Runs all stages cleanly, caches frozen molecular embeddings and trained food representations,
and writes all required machine-readable CSV/JSON deliverables to `results/`:
  - results/clustering_summary.csv
  - results/probes_summary.csv
  - results/retrieval_summary.csv
  - results/stats_tests.json
  - results/interpretability/top_attended_compounds.csv
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from food_embeddings.baselines import run_all_baselines
from food_embeddings.cbow import run_cbow_grid_and_ablations
from food_embeddings.data import load_dataset
from food_embeddings.evaluation import (
    EVAL_PARTS_CACHE_DIR,
    evaluate_all_models,
    export_top_attended_compounds,
)
from food_embeddings.encoders import (
    compute_nonparametric_mol_baselines,
    get_chemberta_embeddings,
    get_molformer_embeddings,
)
from food_embeddings.stats import run_statistical_tests
from food_embeddings.transformer_v1 import run_all_transformer_experiments
from food_embeddings.utils import (
    DEFAULT_SEEDS,
    EMBEDDINGS_CACHE_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_device,
    load_food_embedding,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def load_all_cached_embeddings(
    expected_food_ids: list[str],
    families: Optional[set[str]] = None,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Load all cached food embeddings from results/cache/food_embeddings/."""
    loaded: dict[tuple[str, str, int], np.ndarray] = {}
    if not EMBEDDINGS_CACHE_DIR.exists():
        return loaded
    for path in sorted(EMBEDDINGS_CACHE_DIR.glob("*.npz")):
        stem = path.stem
        parts = stem.split("__")
        if len(parts) != 3 or not parts[2].startswith("seed"):
            continue
        fam, var, seed_str = parts
        if families is not None and fam not in families:
            continue
        seed = int(seed_str[len("seed") :])
        emb, fids = load_food_embedding(stem)
        assert fids == expected_food_ids, f"food_id alignment mismatch in cached {stem}!"
        loaded[(fam, var, seed)] = emb
    return loaded


def run_full_suite(
    seed: int = 42,
    cbow_epochs: int = 20,
    transformer_epochs: int = 100,
    cbow_threads: int = 8,
    eval_workers: int = 8,
    results_dir: Path = RESULTS_DIR,
) -> None:
    t0 = time.perf_counter()
    ensure_dirs()
    set_global_seed(seed)

    logger.info("=== Starting Phase 2 Full Experimental Suite (device=%s, seed=%d) ===", get_device(), seed)
    dataset = load_dataset()
    all_embeddings: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Tabular / Sparse Baselines
    logger.info("--- Stage 1/6: Unsupervised Sparse & Tabular Baselines ---")
    all_embeddings.update(run_all_baselines(dataset, svd_dims=(100, 200, 512), seed=seed, save_cache=True))

    # 2. Frozen Pre-trained Molecular Encoders (cached to results/cache/) + Non-Parametric Baselines
    logger.info("--- Stage 2/6: Frozen Molecular Encoders (ChemBERTa-2 & MoLFormer-XL) ---")
    chem_emb = get_chemberta_embeddings(dataset, batch_size=256, use_cache=True)
    all_embeddings.update(
        compute_nonparametric_mol_baselines(dataset, chem_emb, backbone_name="ChemBERTa", seed=seed, save_cache=True)
    )

    molf_emb = get_molformer_embeddings(dataset, batch_size=64, use_cache=True)
    all_embeddings.update(
        compute_nonparametric_mol_baselines(dataset, molf_emb, backbone_name="MoLFormer", seed=seed, save_cache=True)
    )

    # 3. MVC-TasteFormer + Ablations + SetTransformer_SingleView (5 seeds, GPU)
    logger.info("--- Stage 3/6: MVC-TasteFormer, Ablations & SetTransformer_SingleView ---")
    tf_embs, interp_res = run_all_transformer_experiments(
        dataset=dataset,
        chemberta_emb=chem_emb,
        molformer_emb=molf_emb,
        seeds=DEFAULT_SEEDS,
        epochs=transformer_epochs,
        batch_size=64,
        save_cache=True,
    )
    all_embeddings.update(tf_embs)

    if interp_res is not None and interp_res.attention_weights is not None:
        export_top_attended_compounds(
            dataset=dataset,
            attention_weights=interp_res.attention_weights,
            view_indices=interp_res.view_indices,
            view_pad_masks=interp_res.view_pad_masks,
            use_global_token=True,
            top_n=5,
            out_path=results_dir / "interpretability" / "top_attended_compounds.csv",
        )

    # 4. Multi-View CBOW Grid & Ordering/Pooling Ablations (CPU, deterministic workers=1 per view)
    logger.info("--- Stage 4/6: Multi-View CBOW Grid & Ordering/Pooling Ablations ---")
    all_embeddings.update(
        run_cbow_grid_and_ablations(
            dataset=dataset,
            dims=(50, 100, 150),
            windows=(2, 5, 7, 10),
            ablation_seeds=DEFAULT_SEEDS,
            epochs=cbow_epochs,
            save_cache=True,
            max_threads=cbow_threads,
        )
    )

    # 5. Unified Evaluation Suite (Clustering, 3x10 Stratified CV Probes, LOO Retrieval)
    logger.info("--- Stage 5/6: Unified Evaluation across %d representations ---", len(all_embeddings))
    evaluate_all_models(
        embeddings_dict=all_embeddings,
        dataset=dataset,
        results_dir=results_dir,
        k_values=(10, 15, 20, 25, 30, 35),
        n_splits=3,
        n_repeats=10,
        include_legacy_rbf_diagnostic=True,
        n_workers=eval_workers,
        checkpoint_dir=EVAL_PARTS_CACHE_DIR,
    )

    # 6. Statistical Significance Tests (Friedman + Holm-Wilcoxon)
    logger.info("--- Stage 6/6: Non-Parametric Statistical Tests ---")
    run_statistical_tests(
        probes_csv=results_dir / "probes_summary.csv",
        out_json=results_dir / "stats_tests.json",
        reference_key="Transformer::MVC_TasteFormer_K64",
    )

    elapsed = time.perf_counter() - t0
    logger.info("=== Phase 2 Full Suite COMPLETED in %.1f seconds (%.1f min) ===", elapsed, elapsed / 60.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Phase 2 experimental pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cbow-epochs", type=int, default=20)
    parser.add_argument("--transformer-epochs", type=int, default=100)
    parser.add_argument("--cbow-threads", type=int, default=8)
    parser.add_argument("--eval-only", action="store_true", help="Evaluate cached food embeddings.")
    parser.add_argument("--eval-workers", type=int, default=8, help="Parallel worker processes for evaluation.")
    parser.add_argument(
        "--families",
        nargs="+",
        default=None,
        help="Optional subset of model families to evaluate (e.g., Baseline MolEncoder Transformer CBOW).",
    )
    parser.add_argument(
        "--shard",
        type=str,
        default=None,
        help="Optional shard spec 'i/M' (1-indexed, e.g. '1/3') to split evaluation into chunks.",
    )
    parser.add_argument(
        "--no-write-csv",
        action="store_true",
        help="Compute and checkpoint eval_parts without overwriting final merged CSVs (useful for shards).",
    )
    args = parser.parse_args()
    setup_logging()

    if args.eval_only:
        ds = load_dataset()
        fam_set = set(args.families) if args.families else None
        embs = load_all_cached_embeddings(ds.food_ids, families=fam_set)
        if args.shard:
            idx_str, total_str = args.shard.split("/")
            shard_idx = int(idx_str) - 1
            shard_total = int(total_str)
            all_keys = list(embs.keys())
            shard_keys = [k for i, k in enumerate(all_keys) if i % shard_total == shard_idx]
            embs = {k: embs[k] for k in shard_keys}
            logger.info("Shard %s selected %d/%d representations.", args.shard, len(embs), len(all_keys))
        else:
            logger.info("Loaded %d cached food representations for evaluation.", len(embs))

        evaluate_all_models(
            embeddings_dict=embs,
            dataset=ds,
            results_dir=RESULTS_DIR,
            k_values=(10, 15, 20, 25, 30, 35),
            n_splits=3,
            n_repeats=10,
            include_legacy_rbf_diagnostic=True,
            n_workers=args.eval_workers,
            checkpoint_dir=EVAL_PARTS_CACHE_DIR,
            write_csvs=not args.no_write_csv,
        )
        if not args.no_write_csv and args.families is None and args.shard is None:
            run_statistical_tests(
                probes_csv=RESULTS_DIR / "probes_summary.csv",
                out_json=RESULTS_DIR / "stats_tests.json",
                reference_key="Transformer::MVC_TasteFormer_K64",
            )
        return

    run_full_suite(
        seed=args.seed,
        cbow_epochs=args.cbow_epochs,
        transformer_epochs=args.transformer_epochs,
        cbow_threads=args.cbow_threads,
        eval_workers=args.eval_workers,
    )


if __name__ == "__main__":
    main()
