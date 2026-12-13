"""End-to-end orchestrator for Phase 3 experiments (strictly isolated under `results/phase3/`).

Never modifies or deletes any files under `results/phase2/` or `results/phase2_5/`.
Reuses frozen molecular embeddings (`results/cache/mol_embeddings_*.npz`) and cached
food embeddings (`results/phase2/cache/food_embeddings/` & `results/phase2_5/cache/food_embeddings/`)
strictly read-only.
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

# Set single-threaded BLAS BEFORE NumPy/SciPy imports (critical for Windows spawn workers!)
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity, euclidean_distances
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.evaluation import (
    PROBES_COLUMNS,
    RETRIEVAL_COLUMNS,
    _fit_predict_logreg_fold,
    _safe_silhouette,
    _safe_top3_accuracy,
    evaluate_probes,
    evaluate_retrieval,
    hungarian_macro_metrics,
)
from food_embeddings.encoders import get_chemberta_embeddings, get_molformer_embeddings
from food_embeddings.idf_and_transformer import compute_smooth_idf
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_EMBEDDINGS_DIR,
    PHASE3_DIR,
    PHASE3_EMBEDDINGS_DIR,
    PHASE3_EVAL_PARTS_DIR,
    SINGLETON_FOOD_NAMES,
    TINY_CLASS_NAMES,
    build_annotation_density_1d,
    build_lowdim_tfidf_boundary_models,
    build_nontaste_4view_controls,
    build_subsampled_dataset,
    ensure_phase3_dirs,
    load_any_cached_embedding,
    load_phase3_embedding,
    run_all_loo_ablations_and_temp_audit,
    run_interview_jaccard_audit,
    train_mvc_loo,
)
from food_embeddings.oov import _mol_4view_pool, _mol_mean_pool, run_oov_stress_test
from food_embeddings.bayesian_stats_and_ami import (
    run_all_ami_clustering,
    run_nadeau_bengio_suite,
)
from food_embeddings.utils import (
    CACHE_DIR,
    DEFAULT_SEEDS,
    RESULTS_DIR,
    get_device,
    l2_normalize,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)

# All 14 anchor models listed in Phase 3 Section 6.4
COHORT_ANCHOR_MODELS = (
    ("Baseline", "TFIDF_SVD_d50", (42,)),
    ("Baseline", "TFIDF_SVD_d75", (42,)),
    ("Baseline", "TFIDF_SVD_d100", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d100", (42,)),
    ("Baseline", "BinaryPresence", (42,)),
    ("CBOW", "fixed_order_d100_w10_taste_weighted", DEFAULT_SEEDS),
    ("MolEncoder", "MoLFormer_MeanPool", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "ChemBERTa_IDFTastePool_PCA200", (42,)),
    ("Transformer", "MVC_TasteFormer_v2_NoGate_d256", DEFAULT_SEEDS),
    ("Transformer", "MVC_TasteFormer_v2_d256", DEFAULT_SEEDS),
    ("Fusion", "TFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
    ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
)


def _worker_init_single_thread() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def discover_all_cached_embedding_paths(
    dirs: tuple[Path, ...] = (PHASE2_EMBEDDINGS_DIR, PHASE2_5_EMBEDDINGS_DIR, PHASE3_EMBEDDINGS_DIR),
) -> dict[tuple[str, str, int], Path]:
    """Discover all (model_family, variant, seed) -> .npz paths across Phase 2, 2.5, and 3."""
    found: dict[tuple[str, str, int], Path] = {}
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.npz")):
            parts = p.stem.split("__")
            if len(parts) != 3 or not parts[2].startswith("seed"):
                continue
            fam, var, seed_s = parts
            key = (fam, var, int(seed_s[len("seed") :]))
            found[key] = p
    return found


def _evaluate_probe_and_retrieval_single(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
    checkpoint_path: str,
) -> tuple[list[dict], dict]:
    """Evaluate probes (3x10 CV) + LOO retrieval for one Phase 3 embedding, with 1D handling."""
    cp = Path(checkpoint_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            cached = pickle.load(fh)
        return cached["probes"], cached["retrieval"]

    data = np.load(emb_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)
    fids = [str(x) for x in data["food_ids"].tolist()]
    assert fids == expected_food_ids, f"food_id mismatch in {emb_path}"

    # For 1D scalar features (AnnotationDensity_1D), standardize so cosine is sign-only instead of constant +1
    X_eval = StandardScaler().fit_transform(X).astype(np.float32) if X.shape[1] == 1 else X

    p_rows = evaluate_probes(
        X=X_eval,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        n_splits=3,
        n_repeats=10,
        cv_random_state=42,
    )
    ret = evaluate_retrieval(X_eval, y_true)
    r_row = {
        "model_family": fam,
        "variant": var,
        "seed": int(seed),
        "p_at_5": ret["p_at_5"],
        "r_at_10": ret["r_at_10"],
        "map": ret["map"],
    }

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"probes": p_rows, "retrieval": r_row}, fh)
    tmp.replace(cp)
    return p_rows, r_row


def evaluate_phase3_probes_and_retrieval(
    dataset: FoodDataset,
    n_workers: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate probes & retrieval for all new Phase 3 models and merge read-only with Phase 2 + 2.5."""
    p3_paths = discover_all_cached_embedding_paths(dirs=(PHASE3_EMBEDDINGS_DIR,))
    items = sorted(p3_paths.items(), key=lambda kv: kv[0])
    logger.info("Evaluating probes & retrieval for %d new Phase 3 representations...", len(items))

    p_all: list[dict] = []
    r_all: list[dict] = []
    PHASE3_EVAL_PARTS_DIR.mkdir(parents=True, exist_ok=True)

    if n_workers <= 1 or len(items) <= 1:
        for (fam, var, seed), p in items:
            cp = PHASE3_EVAL_PARTS_DIR / f"{fam}__{var}__seed{seed}.pkl"
            pr, rr = _evaluate_probe_and_retrieval_single(
                fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, str(cp)
            )
            p_all.extend(pr)
            r_all.append(rr)
    else:
        max_w = min(n_workers, len(items))
        with ProcessPoolExecutor(max_workers=max_w, initializer=_worker_init_single_thread) as ex:
            fut_map = {}
            for (fam, var, seed), p in items:
                cp = PHASE3_EVAL_PARTS_DIR / f"{fam}__{var}__seed{seed}.pkl"
                fut = ex.submit(
                    _evaluate_probe_and_retrieval_single,
                    fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, str(cp),
                )
                fut_map[fut] = (fam, var, seed)
            done = 0
            for fut in as_completed(fut_map):
                pr, rr = fut.result()
                p_all.extend(pr)
                r_all.append(rr)
                done += 1
                if done % 5 == 0 or done == len(items):
                    logger.info("Phase 3 probe/retrieval progress: %d / %d", done, len(items))

    df_p3 = pd.DataFrame(p_all, columns=PROBES_COLUMNS)
    df_r3 = pd.DataFrame(r_all, columns=RETRIEVAL_COLUMNS)
    df_p3.to_csv(PHASE3_DIR / "probes_summary_phase3.csv", index=False)
    df_r3.to_csv(PHASE3_DIR / "retrieval_summary_phase3.csv", index=False)

    # Read Phase 2 + 2.5 merged CSVs strictly READ-ONLY
    df_p_prev = pd.read_csv(RESULTS_DIR / "phase2_5" / "probes_summary_all.csv")
    df_r_prev = pd.read_csv(RESULTS_DIR / "phase2_5" / "retrieval_summary_all.csv")

    df_p_all = pd.concat([df_p_prev, df_p3], ignore_index=True)
    df_r_all = pd.concat([df_r_prev, df_r3], ignore_index=True)

    df_p_all.to_csv(PHASE3_DIR / "probes_summary_all.csv", index=False)
    df_r_all.to_csv(PHASE3_DIR / "retrieval_summary_all.csv", index=False)
    logger.info(
        "Wrote combined Phase 2+2.5+3 probes (%d rows) & retrieval (%d rows) to %s",
        len(df_p_all), len(df_r_all), PHASE3_DIR,
    )
    return df_p_all, df_r_all


# ---------------------------------------------------------------------------
# Block 4.2b: Density-Subsampled Control (M = 200)
# ---------------------------------------------------------------------------


def _eval_single_model_summary_for_control(
    X: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    k_clust: int = 30,
    n_splits: int = 3,
    n_repeats: int = 10,
) -> dict:
    """Evaluate LogReg, Cosine kNN-5, LOO retrieval, and spectral_cosine (plus Euclidean Ward for 1D)."""
    X = np.asarray(X, dtype=np.float32)
    is_1d = (X.shape[1] == 1)
    X_std = StandardScaler().fit_transform(X).astype(np.float64)
    X_for_cos = X_std if is_1d else X.astype(np.float64)
    X_l2 = l2_normalize(X_for_cos).astype(np.float64)

    # Probes
    p_rows = evaluate_probes(
        X=X_std.astype(np.float32) if is_1d else X,
        y_true=y_true,
        model_family="ctrl",
        variant="ctrl",
        seed=42,
        n_true_classes=n_classes,
        n_splits=n_splits,
        n_repeats=n_repeats,
        cv_random_state=42,
    )
    df_p = pd.DataFrame(p_rows)
    lr = df_p[df_p["probe_type"] == "logreg"]
    knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]

    # Also compute standardized Euclidean kNN-5 for 1D density clarity
    knn5_euc_f1 = float("nan")
    if is_1d:
        D_euc = np.maximum(euclidean_distances(X_std), 0.0)
        rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
        euc_f1s = []
        for tr_i, va_i in rskf.split(X_std, y_true):
            knn = KNeighborsClassifier(n_neighbors=min(5, len(tr_i)), metric="precomputed")
            knn.fit(D_euc[np.ix_(tr_i, tr_i)], y_true[tr_i])
            pred = knn.predict(D_euc[np.ix_(va_i, tr_i)])
            euc_f1s.append(float(f1_score(y_true[va_i], pred, average="macro", zero_division=0)))
        knn5_euc_f1 = float(np.mean(euc_f1s))

    # LOO Retrieval
    ret = evaluate_retrieval(X_for_cos.astype(np.float32), y_true)

    # Spectral Cosine clustering at k=k_clust
    D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0)
    np.fill_diagonal(D_cos, 0.0)
    S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0)
    np.fill_diagonal(S_cos, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            sp_pred = SpectralClustering(
                n_clusters=k_clust, affinity="precomputed", assign_labels="kmeans", random_state=42
            ).fit_predict(S_cos)
        except Exception:
            sp_pred = np.zeros(len(y_true), dtype=np.int64)

    ari = float(adjusted_rand_score(y_true, sp_pred))
    ami = float(adjusted_mutual_info_score(y_true, sp_pred, average_method="arithmetic"))
    nmi = float(normalized_mutual_info_score(y_true, sp_pred, average_method="arithmetic"))
    mf1, _, _ = hungarian_macro_metrics(y_true, sp_pred, n_true_classes=n_classes)
    sil = _safe_silhouette(D_cos, sp_pred, metric="precomputed")

    # Euclidean Ward at k=k_clust (informative especially for 1D AnnotationDensity)
    D_euc_all = np.maximum(euclidean_distances(X_std if is_1d else X.astype(np.float64)), 0.0)
    np.fill_diagonal(D_euc_all, 0.0)
    ward_pred = AgglomerativeClustering(n_clusters=k_clust, linkage="ward").fit_predict(
        X_std if is_1d else X.astype(np.float64)
    )
    ward_ami = float(adjusted_mutual_info_score(y_true, ward_pred, average_method="arithmetic"))
    ward_nmi = float(normalized_mutual_info_score(y_true, ward_pred, average_method="arithmetic"))
    ward_mf1, _, _ = hungarian_macro_metrics(y_true, ward_pred, n_true_classes=n_classes)

    return {
        "logreg_macro_f1": float(lr["macro_f1"].mean()),
        "logreg_weighted_f1": float(lr["weighted_f1"].mean()),
        "logreg_top3_acc": float(lr["top3_acc"].mean()),
        "knn_cosine_k5_macro_f1": float(knn5["macro_f1"].mean()),
        "knn_euclidean_k5_macro_f1": knn5_euc_f1,
        "loo_p_at_5": float(ret["p_at_5"]),
        "loo_r_at_10": float(ret["r_at_10"]),
        "loo_map": float(ret["map"]),
        "spectral_k30_ari": ari,
        "spectral_k30_ami": ami,
        "spectral_k30_nmi": nmi,
        "spectral_k30_mapped_macro_f1": mf1,
        "spectral_k30_silhouette": sil,
        "ward_k30_ami": ward_ami,
        "ward_k30_nmi": ward_nmi,
        "ward_k30_mapped_macro_f1": ward_mf1,
    }


def _density_eval_worker(
    model_name: str,
    X_m: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    max_compounds: int,
    sub_seed: int,
    median_after: float,
    max_after: int,
) -> dict:
    metrics = _eval_single_model_summary_for_control(
        X=X_m, y_true=y_true, n_classes=n_classes, k_clust=30, n_splits=3, n_repeats=10
    )
    return {
        "max_compounds": int(max_compounds),
        "sub_seed": int(sub_seed),
        "model": model_name,
        "median_compounds_after": median_after,
        "max_compounds_after": max_after,
        **metrics,
    }


def run_density_subsampled_control(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    sub_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_compounds: int = 200,
    epochs: int = 100,
    batch_size: int = 64,
    n_workers: int = 5,
    out_csv: Path = PHASE3_DIR / "density_subsampled_control.csv",
) -> pd.DataFrame:
    """Cap every food with |C(f)| > 200 to uniform M=200 subsample across 5 seeds and re-evaluate 5 models."""
    cache_dir = PHASE3_DIR / "cache" / "density_subsampled"
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for sub_seed in sub_seeds:
        part_csv = cache_dir / f"subsampled_M{max_compounds}_seed{sub_seed}.csv"
        if part_csv.exists():
            rows.extend(pd.read_csv(part_csv).to_dict(orient="records"))
            logger.info("Loaded cached density-subsampled control seed=%d", sub_seed)
            continue

        ds_sub = build_subsampled_dataset(dataset, max_compounds=max_compounds, seed=sub_seed)
        idf_sub, idf_z_sub, _ = compute_smooth_idf(ds_sub.presence_csr)
        sub_counts = np.array([len(fc) for fc in ds_sub.food_compounds], dtype=np.float32)

        # 1. AnnotationDensity_1D (subsampled)
        X_dens = np.log1p(sub_counts)[:, None]

        # 2. TFIDF_SVD_d100 (subsampled)
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        X_tfidf = tfidf.fit_transform(ds_sub.presence_csr)
        svd = TruncatedSVD(n_components=min(100, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1), random_state=42)
        X_svd = svd.fit_transform(X_tfidf).astype(np.float32)

        # 3. MoLFormer_MeanPool (subsampled)
        X_mean = _mol_mean_pool(ds_sub.presence_csr, molformer_emb)

        # 4. MoLFormer_IDFTastePool (subsampled)
        X_idft = _mol_4view_pool(ds_sub.presence_csr, molformer_emb, ds_sub.taste_probs, idf_full=idf_sub)

        # 5. MVC_Primary (NoGate, 256D, trained on subsampled dataset)
        logger.info("Training density-subsampled MVC_Primary (M=%d, seed=%d)...", max_compounds, sub_seed)
        res_mvc = train_mvc_loo(
            dataset=ds_sub,
            mol_embeddings=molformer_emb,
            idf=idf_sub,
            idf_z=idf_z_sub,
            K=64,
            d_h=64,
            use_idf_input=True,
            use_rank_pe=False,
            pooling_mode="scaled_cosine",
            p_drop=0.20,
            tau=0.1,
            epochs=epochs,
            batch_size=batch_size,
            seed=sub_seed,
        )
        X_mvc = res_mvc.embeddings

        model_items = [
            ("Baseline::AnnotationDensity_1D", X_dens),
            ("Baseline::TFIDF_SVD_d100", X_svd),
            ("MolEncoder::MoLFormer_MeanPool", X_mean),
            ("MolEncoder::MoLFormer_IDFTastePool", X_idft),
            ("Transformer::MVC_Primary_NoGate_d256", X_mvc),
        ]
        med_after = float(np.median(sub_counts))
        max_after = int(sub_counts.max())
        seed_rows = []
        if n_workers <= 1:
            for model_name, X_m in model_items:
                seed_rows.append(
                    _density_eval_worker(
                        model_name, X_m, ds_sub.y_true, ds_sub.n_classes,
                        max_compounds, sub_seed, med_after, max_after,
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=min(n_workers, len(model_items))) as ex:
                futs = [
                    ex.submit(
                        _density_eval_worker,
                        model_name, X_m, ds_sub.y_true, ds_sub.n_classes,
                        max_compounds, sub_seed, med_after, max_after,
                    )
                    for model_name, X_m in model_items
                ]
                for fut in as_completed(futs):
                    seed_rows.append(fut.result())

        pd.DataFrame(seed_rows).to_csv(part_csv, index=False)
        rows.extend(seed_rows)
        logger.info("Completed density-subsampled control seed=%d", sub_seed)

    df = pd.DataFrame(rows).sort_values(["model", "sub_seed"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved density-subsampled control (%d rows) to %s", len(df), out_csv)
    return df


# ---------------------------------------------------------------------------
# Block 4.4: Tiny-Class (n < 5) & Singleton-Drop Sensitivity Check
# ---------------------------------------------------------------------------


def _cohort_worker_task(
    fam: str,
    var: str,
    seeds: tuple[int, ...],
    expected_food_ids: list[str],
    y_full: np.ndarray,
    categories_full: list[str],
    subset_specs: list[tuple[str, np.ndarray, int, int]],
) -> list[dict]:
    """Evaluate one anchor model (averaging across its seeds) on all cohort subsets."""
    rows: list[dict] = []
    # Load all seeds for this anchor model
    seed_embs: list[tuple[int, np.ndarray]] = []
    for s in seeds:
        stem = f"{fam}__{var}__seed{s}"
        emb, fids = load_any_cached_embedding(stem)
        assert fids == expected_food_ids, f"food_id mismatch in {stem}"
        seed_embs.append((s, emb))

    for subset_name, keep_mask, n_splits, n_repeats in subset_specs:
        # Remap remaining classes contiguously 0..C-1
        cats_sub = [categories_full[i] for i in np.flatnonzero(keep_mask)]
        uniq_cats = sorted(set(cats_sub))
        cat_to_id = {c: idx for idx, c in enumerate(uniq_cats)}
        y_sub = np.array([cat_to_id[c] for c in cats_sub], dtype=np.int64)
        n_classes = len(uniq_cats)
        k_clust = n_classes

        for s, emb in seed_embs:
            X_sub = emb[keep_mask]
            # Probes
            p_rows = evaluate_probes(
                X=X_sub,
                y_true=y_sub,
                model_family=fam,
                variant=var,
                seed=s,
                n_true_classes=n_classes,
                n_splits=n_splits,
                n_repeats=n_repeats,
                cv_random_state=42,
            )
            df_p = pd.DataFrame(p_rows)
            lr = df_p[df_p["probe_type"] == "logreg"]
            knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]

            # Spectral cosine clustering at k = n_classes
            X_l2 = l2_normalize(X_sub).astype(np.float64)
            D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0)
            np.fill_diagonal(D_cos, 0.0)
            S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0)
            np.fill_diagonal(S_cos, 1.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sp_pred = SpectralClustering(
                    n_clusters=k_clust, affinity="precomputed", assign_labels="kmeans", random_state=42
                ).fit_predict(S_cos)

            ari = float(adjusted_rand_score(y_sub, sp_pred))
            ami = float(adjusted_mutual_info_score(y_sub, sp_pred, average_method="arithmetic"))
            nmi = float(normalized_mutual_info_score(y_sub, sp_pred, average_method="arithmetic"))
            mf1, _, _ = hungarian_macro_metrics(y_sub, sp_pred, n_true_classes=n_classes)
            sil = _safe_silhouette(D_cos, sp_pred, metric="precomputed")

            rows.append(
                {
                    "cohort": subset_name,
                    "cv_scheme": f"{n_splits}x{n_repeats}",
                    "n_foods": int(keep_mask.sum()),
                    "n_classes": int(n_classes),
                    "model_family": fam,
                    "variant": var,
                    "model_key": f"{fam}::{var}",
                    "seed": int(s),
                    "logreg_macro_f1": float(lr["macro_f1"].mean()),
                    "logreg_weighted_f1": float(lr["weighted_f1"].mean()),
                    "logreg_top3_acc": float(lr["top3_acc"].mean()),
                    "knn_cosine_k5_macro_f1": float(knn5["macro_f1"].mean()),
                    "spectral_k_requested": int(k_clust),
                    "spectral_ari": ari,
                    "spectral_ami": ami,
                    "spectral_nmi": nmi,
                    "spectral_mapped_macro_f1": mf1,
                    "spectral_silhouette": sil,
                }
            )
    return rows


def run_cohort_sensitivity_check(
    dataset: FoodDataset,
    n_workers: int = 8,
    out_csv: Path = PHASE3_DIR / "cohort_sensitivity.csv",
) -> pd.DataFrame:
    """Evaluate 14 anchor models under full_683, no_tiny_classes (3x10 & 5x6), drop_4_singletons, strict_clean_27."""
    N = dataset.n_foods
    is_tiny = np.array([c in TINY_CLASS_NAMES for c in dataset.categories], dtype=bool)
    is_singleton = np.array([f in SINGLETON_FOOD_NAMES for f in dataset.food_ids], dtype=bool)

    mask_full = np.ones(N, dtype=bool)
    mask_no_tiny = ~is_tiny
    mask_drop_sing = ~is_singleton
    mask_strict_27 = (~is_tiny) & (~is_singleton)

    assert int(mask_no_tiny.sum()) == 672, f"Expected 672 foods in no_tiny_classes, got {mask_no_tiny.sum()}"
    assert int(mask_drop_sing.sum()) == 679, f"Expected 679 foods in drop_4_singletons, got {mask_drop_sing.sum()}"
    assert int(mask_strict_27.sum()) == 668, f"Expected 668 foods in strict_clean_27, got {mask_strict_27.sum()}"

    subset_specs = [
        ("full_683", mask_full, 3, 10),
        ("no_tiny_classes", mask_no_tiny, 3, 10),
        ("no_tiny_classes", mask_no_tiny, 5, 6),
        ("drop_4_singletons", mask_drop_sing, 3, 10),
        ("strict_clean_27", mask_strict_27, 3, 10),
        ("strict_clean_27", mask_strict_27, 5, 6),
    ]

    all_rows: list[dict] = []
    if n_workers <= 1:
        for fam, var, seeds in COHORT_ANCHOR_MODELS:
            all_rows.extend(
                _cohort_worker_task(
                    fam, var, seeds, dataset.food_ids, dataset.y_true, dataset.categories, subset_specs
                )
            )
    else:
        max_w = min(n_workers, len(COHORT_ANCHOR_MODELS))
        logger.info("Running cohort sensitivity across %d anchor models using %d workers...", len(COHORT_ANCHOR_MODELS), max_w)
        with ProcessPoolExecutor(max_workers=max_w, initializer=_worker_init_single_thread) as ex:
            futs = [
                ex.submit(
                    _cohort_worker_task,
                    fam, var, seeds, dataset.food_ids, dataset.y_true, dataset.categories, subset_specs,
                )
                for fam, var, seeds in COHORT_ANCHOR_MODELS
            ]
            for fut in as_completed(futs):
                all_rows.extend(fut.result())

    df_raw = pd.DataFrame(all_rows)
    # Aggregate across seeds for clean reporting (keep seed-averaged summary)
    df_agg = (
        df_raw.groupby(["cohort", "cv_scheme", "n_foods", "n_classes", "model_family", "variant", "model_key"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            logreg_macro_f1=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1=("logreg_weighted_f1", "mean"),
            logreg_top3_acc=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1=("knn_cosine_k5_macro_f1", "mean"),
            spectral_k_requested=("spectral_k_requested", "first"),
            spectral_ari=("spectral_ari", "mean"),
            spectral_ami=("spectral_ami", "mean"),
            spectral_nmi=("spectral_nmi", "mean"),
            spectral_mapped_macro_f1=("spectral_mapped_macro_f1", "mean"),
            spectral_silhouette=("spectral_silhouette", "mean"),
        )
        .sort_values(["cohort", "cv_scheme", "logreg_macro_f1"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_agg.to_csv(out_csv, index=False)
    df_raw.to_csv(out_csv.with_name("cohort_sensitivity_per_seed.csv"), index=False)
    logger.info("Saved cohort sensitivity (%d summary rows) to %s", len(df_agg), out_csv)
    return df_agg


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3 experimental suite (isolated in results/phase3/).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["models", "eval_stats", "ami", "oov", "density", "cohort"],
        choices=["models", "eval_stats", "ami", "oov", "density", "cohort"],
        help="Stages to run (default: all 6 stages in order).",
    )
    args = parser.parse_args()
    setup_logging()
    ensure_phase3_dirs()
    set_global_seed(42)

    assert (CACHE_DIR / "mol_embeddings_chemberta.npz").exists(), "Missing cached ChemBERTa embeddings!"
    assert (CACHE_DIR / "mol_embeddings_molformer.npz").exists(), "Missing cached MoLFormer embeddings!"

    t0 = time.perf_counter()
    ds = load_dataset()
    idf, idf_z, _ = compute_smooth_idf(ds.presence_csr)
    chem_emb = get_chemberta_embeddings(ds, use_cache=True)
    molf_emb = get_molformer_embeddings(ds, use_cache=True)

    if "models" in args.stages:
        logger.info("=== Phase 3 Stage [models]: Building LOO ablations, Jaccard audit, & Block 4 controls ===")
        run_interview_jaccard_audit(ds, idf, K=64)
        build_lowdim_tfidf_boundary_models(ds, idf, dims=(30, 50, 75), seed=42, save_cache=True)
        build_annotation_density_1d(ds, seed=42, save_cache=True)
        build_nontaste_4view_controls(ds, molf_emb, idf, seeds=DEFAULT_SEEDS, save_cache=True)
        logger.info("Running Block 3 LOO ablations + attention/temp audit on %s...", get_device())
        run_all_loo_ablations_and_temp_audit(
            dataset=ds,
            molformer_emb=molf_emb,
            chemberta_emb=chem_emb,
            idf=idf,
            idf_z=idf_z,
            seeds=DEFAULT_SEEDS,
            epochs=args.epochs,
            batch_size=args.batch_size,
            save_cache=True,
        )

    if "eval_stats" in args.stages:
        logger.info("=== Phase 3 Stage [eval_stats]: Evaluating new models + Nadeau & Bengio / Bayesian stats ===")
        df_p_all, _ = evaluate_phase3_probes_and_retrieval(ds, n_workers=args.workers)
        run_nadeau_bengio_suite(df_p_all)

    if "ami" in args.stages:
        logger.info("=== Phase 3 Stage [ami]: Full AMI & Single-Partition k=30 Clustering Re-Evaluation ===")
        all_paths = discover_all_cached_embedding_paths()
        logger.info("Discovered %d total cached food embeddings across Phase 2 + 2.5 + 3.", len(all_paths))
        run_all_ami_clustering(all_paths, ds, k_values=(10, 15, 20, 25, 30, 35), n_workers=args.workers)

    if "oov" in args.stages:
        logger.info("=== Phase 3 Stage [oov]: OOV Generalization Stress Test (Scenarios A & B) ===")
        run_oov_stress_test(
            dataset=ds,
            molformer_emb=molf_emb,
            oov_seeds=DEFAULT_SEEDS,
            holdout_fracs=(0.0, 0.25, 0.50, 0.75),
            epochs=args.epochs,
            batch_size=args.batch_size,
            n_splits=3,
            n_repeats=5,
            n_workers=min(args.workers, 7),
        )

    if "density" in args.stages:
        logger.info("=== Phase 3 Stage [density]: Density-Subsampled Control (M=200) ===")
        run_density_subsampled_control(
            dataset=ds,
            molformer_emb=molf_emb,
            sub_seeds=DEFAULT_SEEDS,
            max_compounds=200,
            epochs=args.epochs,
            batch_size=args.batch_size,
            n_workers=min(args.workers, 5),
        )

    if "cohort" in args.stages:
        logger.info("=== Phase 3 Stage [cohort]: Tiny-Class & Singleton-Drop Sensitivity Check ===")
        run_cohort_sensitivity_check(ds, n_workers=min(args.workers, 8))

    logger.info("Phase 3 run complete in %.1fs.", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
