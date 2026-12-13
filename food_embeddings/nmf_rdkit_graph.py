"""Option A Block 1: AnnotationDensity (1D) Euclidean Audit & Three Natural Unsupervised Baselines.

Implements strictly under `results/option_a/` (zero edits to prior phases):
1. AnnotationDensity (1D) cosine degeneracy audit + well-defined Euclidean clustering, kNN-5, and LOO retrieval.
2. NMF baselines: TFIDF_NMF_d{75,100} and Taste_TFIDF_NMF_d{75,100}.
3. Pooled RDKit 2D physicochemical descriptors (Mean, IDF, IDFTaste, IDFTaste_PCA100) + OOV Scenario B & M=200.
4. Bipartite Food-Compound Graph baselines: NormBiAdj_SVD_d100, LightGCN_2Hop_d100, and BipartiteGAE_d128 (5 seeds).
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy import sparse
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import (
    PROBES_COLUMNS,
    _fit_predict_logreg_fold,
    _safe_silhouette,
    _safe_top3_accuracy,
    evaluate_probes,
    evaluate_retrieval,
    hungarian_macro_metrics,
)
from food_embeddings.fingerprints_and_sparse4v import (
    build_sparse_4view_block_matrix,
    evaluate_spectral_cosine_with_ami,
)
from food_embeddings.idf_and_transformer import compute_smooth_idf
from food_embeddings.ablations_and_controls import build_subsampled_dataset
from food_embeddings.oov import (
    _mol_4view_pool,
    _mol_mean_pool,
    _restrict_presence_to_mask,
    compute_seen_only_idf,
    evaluate_asymmetric_probes,
    split_vocabulary_disjoint_halves,
)
from food_embeddings.ablation_pipeline import _eval_single_model_summary_for_control
from food_embeddings.utils import DEFAULT_SEEDS, RESULTS_DIR, get_device, l2_normalize, set_global_seed

logger = logging.getLogger(__name__)

# Strictly isolated Option A directories
OPT_A_DIR = RESULTS_DIR / "option_a"
OPT_A_CACHE_DIR = OPT_A_DIR / "cache"
OPT_A_EMBEDDINGS_DIR = OPT_A_CACHE_DIR / "food_embeddings"
OPT_A_EVAL_PARTS_DIR = OPT_A_CACHE_DIR / "eval_parts"


def ensure_opt_a_dirs(base_dir: Path = OPT_A_DIR) -> None:
    for d in (
        base_dir,
        base_dir / "cache",
        base_dir / "cache" / "food_embeddings",
        base_dir / "cache" / "eval_parts",
        base_dir / "cache" / "inductive",
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_opt_a_embedding(
    stem: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    meta: Optional[dict] = None,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{stem}.npz"
    payload: dict = {
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "food_ids": np.asarray(food_ids, dtype=object),
    }
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(out, **payload)
    return out


def load_opt_a_embedding(
    stem: str,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> tuple[np.ndarray, list[str]]:
    data = np.load(cache_dir / f"{stem}.npz", allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]


# ---------------------------------------------------------------------------
# Section 3.1: AnnotationDensity (1D) Degeneracy Audit & Euclidean Fix
# ---------------------------------------------------------------------------


def evaluate_euclidean_retrieval(X: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Leave-One-Out Euclidean retrieval (sorting by ascending Euclidean distance, excluding self)."""
    X_64 = np.asarray(X, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = len(y_true)
    D = np.maximum(euclidean_distances(X_64), 0.0)
    np.fill_diagonal(D, np.inf)

    p5_list = np.zeros(N, dtype=np.float64)
    r10_list = np.zeros(N, dtype=np.float64)
    ap_list = np.zeros(N, dtype=np.float64)

    for i in range(N):
        order = np.argsort(D[i], kind="mergesort")[:-1]
        rel = (y_true[order] == y_true[i]).astype(np.float64)
        n_rel = int(rel.sum())
        if n_rel == 0:
            continue
        p5_list[i] = rel[: min(5, len(rel))].sum() / float(min(5, len(rel)))
        r10_list[i] = rel[: min(10, len(rel))].sum() / float(n_rel)
        rel_pos = np.flatnonzero(rel > 0.5)
        cum_rel = np.arange(1, len(rel_pos) + 1, dtype=np.float64)
        ap_list[i] = (cum_rel / (rel_pos.astype(np.float64) + 1.0)).mean()

    return {
        "p_at_5": float(p5_list.mean()),
        "r_at_10": float(r10_list.mean()),
        "map": float(ap_list.mean()),
    }


def evaluate_annotation_density_1d_euclidean(
    counts: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    k_clust: int = 30,
) -> dict:
    """Audit raw/z-scored cosine degeneracy and compute well-defined Euclidean metrics on log(1+|C(f)|)."""
    x_raw = np.log1p(np.asarray(counts, dtype=np.float64))[:, None]
    x_z = (x_raw - x_raw.mean()) / (x_raw.std() + 1e-12)
    N = len(y_true)

    # 1. Verify cosine degeneracy
    cos_raw = np.round(cosine_similarity(x_raw), 6)
    cos_z = np.round(cosine_similarity(x_z), 6)
    tri_mask = ~np.eye(N, dtype=bool)
    uniq_cos_raw = np.unique(cos_raw[tri_mask])
    uniq_cos_z = np.unique(cos_z[tri_mask])

    # 2. Verify non-degenerate Euclidean distance matrix
    D_euc = np.maximum(euclidean_distances(x_raw), 0.0)
    offdiag_euc = D_euc[tri_mask]
    n_unique_euc = int(len(np.unique(np.round(offdiag_euc, 8))))

    # 3. Euclidean clustering: agg_ward and agg_average at k=30
    clust_res = {}
    for linkage in ("ward", "average"):
        if linkage == "ward":
            yp = AgglomerativeClustering(n_clusters=k_clust, linkage="ward").fit_predict(x_raw)
        else:
            yp = AgglomerativeClustering(n_clusters=k_clust, metric="precomputed", linkage="average").fit_predict(D_euc)
        ari = float(adjusted_rand_score(y_true, yp))
        ami = float(adjusted_mutual_info_score(y_true, yp, average_method="arithmetic"))
        nmi = float(normalized_mutual_info_score(y_true, yp, average_method="arithmetic"))
        mf1, _, _ = hungarian_macro_metrics(y_true, yp, n_true_classes=n_classes)
        sil = _safe_silhouette(D_euc, yp, metric="precomputed")
        clust_res[linkage] = {"ari": ari, "ami": ami, "nmi": nmi, "mapped_macro_f1": mf1, "silhouette": sil}

    # 4. 3x10 Stratified CV: LogReg & Euclidean kNN-5
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    lr_f1s, lr_wf1s, lr_t3s = [], [], []
    knn_f1s, knn_wf1s, knn_t3s = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, va_i in rskf.split(x_raw, y_true):
            y_tr, y_va = y_true[tr_i], y_true[va_i]
            lp, lpr = _fit_predict_logreg_fold(x_raw[tr_i], y_tr, x_raw[va_i], n_classes=n_classes, inner_splits=2)
            lr_f1s.append(float(f1_score(y_va, lp, average="macro", zero_division=0)))
            lr_wf1s.append(float(f1_score(y_va, lp, average="weighted", zero_division=0)))
            lr_t3s.append(_safe_top3_accuracy(y_va, lpr, n_classes))

            knn = KNeighborsClassifier(n_neighbors=5, metric="precomputed")
            knn.fit(D_euc[np.ix_(tr_i, tr_i)], y_tr)
            kp = knn.predict(D_euc[np.ix_(va_i, tr_i)])
            kpr_raw = knn.predict_proba(D_euc[np.ix_(va_i, tr_i)])
            kpr = np.zeros((len(va_i), n_classes), dtype=np.float64)
            kpr[:, knn.classes_] = kpr_raw
            knn_f1s.append(float(f1_score(y_va, kp, average="macro", zero_division=0)))
            knn_wf1s.append(float(f1_score(y_va, kp, average="weighted", zero_division=0)))
            knn_t3s.append(_safe_top3_accuracy(y_va, kpr, n_classes))

    # 5. LOO Euclidean Retrieval
    ret_euc = evaluate_euclidean_retrieval(x_raw, y_true)

    return {
        "feature": "log(1 + |C(f)|)",
        "n_foods": N,
        "raw_cosine_unique_values": ",".join(f"{v:.1f}" for v in uniq_cos_raw.tolist()),
        "raw_cosine_n_unique": int(len(uniq_cos_raw)),
        "zscored_cosine_unique_values": ",".join(f"{v:.1f}" for v in uniq_cos_z.tolist()),
        "zscored_cosine_n_unique": int(len(uniq_cos_z)),
        "euc_offdiag_n_unique": n_unique_euc,
        "euc_offdiag_min": float(offdiag_euc.min()),
        "euc_offdiag_median": float(np.median(offdiag_euc)),
        "euc_offdiag_max": float(offdiag_euc.max()),
        "logreg_macro_f1": float(np.mean(lr_f1s)),
        "logreg_weighted_f1": float(np.mean(lr_wf1s)),
        "logreg_top3_acc": float(np.mean(lr_t3s)),
        "knn_euclidean_k5_macro_f1": float(np.mean(knn_f1s)),
        "knn_euclidean_k5_weighted_f1": float(np.mean(knn_wf1s)),
        "knn_euclidean_k5_top3_acc": float(np.mean(knn_t3s)),
        "loo_euclidean_p_at_5": ret_euc["p_at_5"],
        "loo_euclidean_r_at_10": ret_euc["r_at_10"],
        "loo_euclidean_map": ret_euc["map"],
        "agg_ward_k30_ari": clust_res["ward"]["ari"],
        "agg_ward_k30_ami": clust_res["ward"]["ami"],
        "agg_ward_k30_nmi": clust_res["ward"]["nmi"],
        "agg_ward_k30_mapped_macro_f1": clust_res["ward"]["mapped_macro_f1"],
        "agg_ward_k30_silhouette": clust_res["ward"]["silhouette"],
        "agg_average_k30_ari": clust_res["average"]["ari"],
        "agg_average_k30_ami": clust_res["average"]["ami"],
        "agg_average_k30_nmi": clust_res["average"]["nmi"],
        "agg_average_k30_mapped_macro_f1": clust_res["average"]["mapped_macro_f1"],
        "agg_average_k30_silhouette": clust_res["average"]["silhouette"],
    }


def run_annotation_density_audit(
    dataset: FoodDataset,
    out_csv: Path = OPT_A_DIR / "annotation_density_audit.csv",
) -> pd.DataFrame:
    counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.int64)
    res = evaluate_annotation_density_1d_euclidean(counts, dataset.y_true, dataset.n_classes, k_clust=30)
    df = pd.DataFrame([res])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info(
        "AnnotationDensity 1D audit: raw_cos=%s, z_cos=%s | euc kNN-5=%.4f, euc MAP=%.4f, Ward AMI=%.4f, Avg AMI=%.4f",
        res["raw_cosine_unique_values"],
        res["zscored_cosine_unique_values"],
        res["knn_euclidean_k5_macro_f1"],
        res["loo_euclidean_map"],
        res["agg_ward_k30_ami"],
        res["agg_average_k30_ami"],
    )
    return df


# ---------------------------------------------------------------------------
# Section 3.2: Non-Negative Matrix Factorization (NMF)
# ---------------------------------------------------------------------------


def build_nmf_baselines(
    dataset: FoodDataset,
    idf: np.ndarray,
    dims: tuple[int, ...] = (75, 100),
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Fit NMF(init='nndsvda', max_iter=500, random_state=42) on TF-IDF and 4-block Taste-TF-IDF."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    X_tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True).fit_transform(
        dataset.presence_csr
    )
    M_taste, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, dataset.taste_probs)

    for prefix, mat in (("TFIDF_NMF", X_tfidf), ("Taste_TFIDF_NMF", M_taste)):
        for d in dims:
            var = f"{prefix}_d{d}"
            stem = f"Baseline__{var}__seed{seed}"
            if save_cache and (cache_dir / f"{stem}.npz").exists():
                W, fids = load_opt_a_embedding(stem, cache_dir=cache_dir)
                assert fids == dataset.food_ids
                outputs[("Baseline", var, seed)] = W
                continue
            t0 = time.perf_counter()
            eff_d = min(d, mat.shape[0] - 1, mat.shape[1] - 1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                nmf = NMF(n_components=eff_d, init="nndsvda", max_iter=500, random_state=seed)
                W = nmf.fit_transform(mat).astype(np.float32)
            dt = time.perf_counter() - t0
            assert np.isfinite(W).all() and (W >= 0.0).all(), f"Invalid NMF output for {var}"
            outputs[("Baseline", var, seed)] = W
            if save_cache:
                save_opt_a_embedding(stem, W, dataset.food_ids, meta={"fit_time_s": dt}, cache_dir=cache_dir)
            logger.info("Built Baseline::%s shape=%s in %.2fs", var, W.shape, dt)

    return outputs


# ---------------------------------------------------------------------------
# Section 3.3: Pooled RDKit 2D Physicochemical Descriptors
# ---------------------------------------------------------------------------


def _rdkit2d_chunk_worker(smiles_chunk: list[str]) -> np.ndarray:
    """Compute all RDKit 2D descriptors for a chunk of SMILES."""
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    desc_fns = [fn for _, fn in Descriptors._descList]
    out = np.empty((len(smiles_chunk), len(desc_fns)), dtype=np.float64)
    for i, smi in enumerate(smiles_chunk):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out[i, :] = np.nan
            continue
        for j, fn in enumerate(desc_fns):
            try:
                out[i, j] = float(fn(mol))
            except Exception:
                out[i, j] = np.nan
    return out


def extract_rdkit2d_descriptors(
    smiles_list: list[str],
    n_workers: int = 12,
    cache_path: Optional[Path] = OPT_A_CACHE_DIR / "rdkit2d_desc.npy",
    meta_path: Optional[Path] = OPT_A_CACHE_DIR / "rdkit2d_desc_meta.json",
) -> tuple[np.ndarray, dict]:
    """Compute all finite, non-constant RDKit 2D descriptors across V SMILES, clip +-1e6, z-score."""
    V = len(smiles_list)
    if cache_path is not None and cache_path.exists() and meta_path is not None and meta_path.exists():
        arr = np.load(cache_path)
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        if arr.shape[0] == V:
            logger.info("Loaded cached RDKit2D descriptors: shape=%s", arr.shape)
            return arr.astype(np.float32, copy=False), meta

    desc_names = [name for name, _ in Descriptors._descList]
    t0 = time.perf_counter()
    if n_workers <= 1 or V < 500:
        raw = _rdkit2d_chunk_worker(smiles_list)
        eff_w = 1
    else:
        eff_w = min(n_workers, 14)
        chunks = [smiles_list[i::eff_w] for i in range(eff_w)]
        # Preserve exact row order by splitting contiguous chunks
        bounds = np.linspace(0, V, eff_w + 1, dtype=int)
        chunks = [smiles_list[bounds[k] : bounds[k + 1]] for k in range(eff_w)]
        with ProcessPoolExecutor(max_workers=eff_w) as ex:
            parts = list(ex.map(_rdkit2d_chunk_worker, chunks))
        raw = np.vstack(parts)
    dt_extract = time.perf_counter() - t0

    # Keep strictly finite columns (no NaN/Inf across all V compounds), clip outliers at +-1e6, drop zero-var
    finite_cols = np.all(np.isfinite(raw), axis=0)
    raw_f = np.clip(raw[:, finite_cols], -1e6, 1e6)
    names_f = [desc_names[j] for j in np.flatnonzero(finite_cols)]

    means = raw_f.mean(axis=0)
    stds = raw_f.std(axis=0)
    nonconst = stds > 1e-8
    Z = ((raw_f[:, nonconst] - means[nonconst]) / stds[nonconst]).astype(np.float32)
    kept_names = [names_f[j] for j in np.flatnonzero(nonconst)]

    assert np.isfinite(Z).all(), "RDKit2D standardized descriptors contain non-finite values!"
    meta = {
        "n_compounds": V,
        "n_total_rdkit_desc": len(desc_names),
        "n_finite_desc": int(finite_cols.sum()),
        "n_kept_desc": int(Z.shape[1]),
        "extract_workers": eff_w,
        "extract_time_s": float(dt_extract),
        "kept_descriptor_names": kept_names,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, Z)
    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
    logger.info(
        "Extracted RDKit2D descriptors: %d / %d kept across %d SMILES in %.2fs (%d workers)",
        Z.shape[1], len(desc_names), V, dt_extract, eff_w,
    )
    return Z, meta


def build_rdkit2d_food_embeddings(
    dataset: FoodDataset,
    rdkit2d: np.ndarray,
    idf: np.ndarray,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build 4 food-level pooled RDKit2D representations (Mean, IDF, IDFTaste, IDFTaste_PCA100)."""
    X_bin = dataset.presence_csr.astype(np.float64)
    E = np.asarray(rdkit2d, dtype=np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    tp_64 = dataset.taste_probs.astype(np.float64)

    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. MeanPool
    counts = np.asarray(X_bin.sum(axis=1)).ravel() + 1e-8
    outputs[("RDKit2D", "RDKit2D_MeanPool", seed)] = ((X_bin @ E) / counts[:, None]).astype(np.float32)

    # 2. IDFPool
    W_idf = X_bin.multiply(idf_64).tocsr()
    den_idf = np.asarray(W_idf.sum(axis=1)).ravel() + 1e-8
    outputs[("RDKit2D", "RDKit2D_IDFPool", seed)] = ((W_idf @ E) / den_idf[:, None]).astype(np.float32)

    # 3. IDFTastePool (4 views, per-view L2-normalized)
    blocks = []
    for t in range(4):
        W_t = X_bin.multiply(idf_64 * tp_64[:, t]).tocsr()
        den_t = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U_t = ((W_t @ E) / den_t[:, None]).astype(np.float32)
        blocks.append(l2_normalize(U_t))
    U_idft = np.concatenate(blocks, axis=1).astype(np.float32)
    outputs[("RDKit2D", "RDKit2D_IDFTastePool", seed)] = U_idft

    # 4. IDFTastePool_PCA100
    U_l2 = l2_normalize(U_idft).astype(np.float64)
    eff_d = min(100, U_l2.shape[0] - 1, U_l2.shape[1])
    Z_pca = PCA(n_components=eff_d, whiten=False, random_state=seed).fit_transform(U_l2).astype(np.float32)
    outputs[("RDKit2D", "RDKit2D_IDFTastePool_PCA100", seed)] = Z_pca

    if save_cache:
        for (fam, var, s), arr in outputs.items():
            save_opt_a_embedding(f"{fam}__{var}__seed{s}", arr, dataset.food_ids, cache_dir=cache_dir)
            logger.info("Cached %s::%s shape=%s", fam, var, arr.shape)

    return outputs


def run_rdkit2d_oov_and_density(
    dataset: FoodDataset,
    rdkit2d: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    out_csv: Path = OPT_A_DIR / "rdkit2d_oov_and_density.csv",
) -> pd.DataFrame:
    """Evaluate RDKit2D_MeanPool & RDKit2D_IDFTastePool under 100% OOV Scenario B and M=200 random capping."""
    rows: list[dict] = []
    V = dataset.n_compounds

    # 1. 100% Disjoint OOV (Scenario B, 5 seeds)
    for oov_seed in seeds:
        mask_a, mask_b = split_vocabulary_disjoint_halves(V, seed=oov_seed)
        idf_info = compute_seen_only_idf(dataset.presence_csr, mask_a)
        X_a = _restrict_presence_to_mask(dataset.presence_csr, mask_a)
        X_b = _restrict_presence_to_mask(dataset.presence_csr, mask_b)
        nonempty_b = np.asarray(X_b.sum(axis=1)).ravel() > 0

        E_mean_a = _mol_mean_pool(X_a, rdkit2d)
        E_mean_b = _mol_mean_pool(X_b, rdkit2d)
        E_idft_a = _mol_4view_pool(X_a, rdkit2d, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
        E_idft_b_med = _mol_4view_pool(X_b, rdkit2d, dataset.taste_probs, idf_full=idf_info["idf_median_full"])

        for m_name, E_tr, E_te in (
            ("RDKit2D_MeanPool", E_mean_a, E_mean_b),
            ("RDKit2D_IDFTastePool_MedianOOV", E_idft_a, E_idft_b_med),
        ):
            frows = evaluate_asymmetric_probes(
                E_tr, E_te, dataset.y_true, dataset.n_classes,
                test_nonempty_mask=nonempty_b, n_splits=3, n_repeats=5, cv_random_state=42,
            )
            df_f = pd.DataFrame(frows)
            for sub_name, grp in df_f.groupby("eval_subset"):
                rows.append(
                    {
                        "benchmark": f"OOV_ScenarioB_{sub_name}",
                        "model": m_name,
                        "seed": int(oov_seed),
                        "logreg_macro_f1": float(grp["logreg_macro_f1"].mean()),
                        "logreg_weighted_f1": float(grp["logreg_weighted_f1"].mean()),
                        "logreg_top3_acc": float(grp["logreg_top3_acc"].mean()),
                        "knn_cosine_k5_macro_f1": float(grp["knn_cosine_k5_macro_f1"].mean()),
                        "loo_map": float("nan"),
                        "spectral_k30_ami": float("nan"),
                        "spectral_k30_mapped_macro_f1": float("nan"),
                    }
                )

    # 2. M=200 random capping (5 seeds)
    for sub_seed in seeds:
        ds_sub = build_subsampled_dataset(dataset, max_compounds=200, seed=sub_seed)
        idf_sub, _, _ = compute_smooth_idf(ds_sub.presence_csr)
        E_mean = _mol_mean_pool(ds_sub.presence_csr, rdkit2d)
        E_idft = _mol_4view_pool(ds_sub.presence_csr, rdkit2d, ds_sub.taste_probs, idf_full=idf_sub)
        for m_name, X_m in (("RDKit2D_MeanPool", E_mean), ("RDKit2D_IDFTastePool", E_idft)):
            m = _eval_single_model_summary_for_control(
                X_m, ds_sub.y_true, ds_sub.n_classes, k_clust=30, n_splits=3, n_repeats=10
            )
            rows.append(
                {
                    "benchmark": "DensityCapped_M200",
                    "model": m_name,
                    "seed": int(sub_seed),
                    "logreg_macro_f1": m["logreg_macro_f1"],
                    "logreg_weighted_f1": m["logreg_weighted_f1"],
                    "logreg_top3_acc": m["logreg_top3_acc"],
                    "knn_cosine_k5_macro_f1": m["knn_cosine_k5_macro_f1"],
                    "loo_map": m["loo_map"],
                    "spectral_k30_ami": m["spectral_k30_ami"],
                    "spectral_k30_mapped_macro_f1": m["spectral_k30_mapped_macro_f1"],
                }
            )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved RDKit2D OOV & M=200 control (%d rows) to %s", len(df), out_csv)
    return df


# ---------------------------------------------------------------------------
# Section 3.4: Bipartite Food-Compound Graph Baselines
# ---------------------------------------------------------------------------


def build_symmetric_norm_bipartite_adj(
    presence_csr: sparse.csr_matrix,
    idf: np.ndarray,
) -> sparse.csr_matrix:
    """Build symmetric degree-normalized bipartite adjacency A_tilde = D_f^{-1/2} X_idf D_c^{-1/2}."""
    X_idf = presence_csr.astype(np.float64).multiply(np.asarray(idf, dtype=np.float64)).tocsr()
    d_f = np.asarray(X_idf.sum(axis=1)).ravel()
    d_c = np.asarray(X_idf.sum(axis=0)).ravel()
    inv_sqrt_f = np.where(d_f > 0.0, 1.0 / np.sqrt(np.maximum(d_f, 1e-12)), 0.0)
    inv_sqrt_c = np.where(d_c > 0.0, 1.0 / np.sqrt(np.maximum(d_c, 1e-12)), 0.0)
    A_tilde = sparse.diags(inv_sqrt_f) @ X_idf @ sparse.diags(inv_sqrt_c)
    return A_tilde.tocsr()


class BipartiteGAE(nn.Module):
    """Lightweight 2-layer Bipartite Graph Autoencoder over food-compound edges."""

    def __init__(self, d_food_in: int, d_comp_in: int, d_h: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.food_in = nn.Sequential(nn.Linear(d_food_in, d_h), nn.LayerNorm(d_h), nn.GELU())
        self.comp_in = nn.Sequential(nn.Linear(d_comp_in, d_h), nn.LayerNorm(d_h), nn.GELU())

        self.comp_self1 = nn.Linear(d_h, d_h)
        self.comp_ln1 = nn.LayerNorm(d_h)
        self.food_self1 = nn.Linear(d_h, d_h)
        self.food_ln1 = nn.LayerNorm(d_h)

        self.comp_self2 = nn.Linear(d_h, d_h)
        self.comp_ln2 = nn.LayerNorm(d_h)
        self.food_self2 = nn.Linear(d_h, d_h)
        self.food_ln2 = nn.LayerNorm(d_h)
        self.drop = nn.Dropout(dropout)

    def encode(
        self,
        x_f: torch.Tensor,
        x_c: torch.Tensor,
        A_sp: torch.Tensor,
        AT_sp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_f0 = self.food_in(x_f)
        h_c0 = self.comp_in(x_c)

        h_c1 = F.gelu(self.comp_ln1(self.comp_self1(h_c0) + torch.sparse.mm(AT_sp, h_f0)))
        h_c1 = self.drop(h_c1)
        h_f1 = F.gelu(self.food_ln1(self.food_self1(h_f0) + torch.sparse.mm(A_sp, h_c1)))
        h_f1 = self.drop(h_f1)

        h_c2 = self.comp_ln2(self.comp_self2(h_c1) + torch.sparse.mm(AT_sp, h_f1))
        h_f2 = self.food_ln2(self.food_self2(h_f1) + torch.sparse.mm(A_sp, h_c2))
        return h_f2, h_c2


def train_bipartite_gae(
    A_tilde: sparse.csr_matrix,
    presence_csr: sparse.csr_matrix,
    food_init_feat: np.ndarray,
    comp_init_feat: np.ndarray,
    d_h: int = 128,
    epochs: int = 60,
    edges_per_step: int = 65536,
    steps_per_epoch: int = 4,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: Optional[str] = None,
) -> tuple[np.ndarray, float]:
    """Train 2-layer BipartiteGAE strictly unsupervised with negative-sampled edge BCE."""
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))
    N, V = A_tilde.shape

    A_coo = A_tilde.tocoo()
    idx_A = torch.tensor(np.vstack([A_coo.row, A_coo.col]), dtype=torch.long, device=dev)
    val_A = torch.tensor(A_coo.data, dtype=torch.float32, device=dev)
    A_sp = torch.sparse_coo_tensor(idx_A, val_A, size=(N, V), device=dev).coalesce()

    AT_coo = A_tilde.T.tocoo()
    idx_AT = torch.tensor(np.vstack([AT_coo.row, AT_coo.col]), dtype=torch.long, device=dev)
    val_AT = torch.tensor(AT_coo.data, dtype=torch.float32, device=dev)
    AT_sp = torch.sparse_coo_tensor(idx_AT, val_AT, size=(V, N), device=dev).coalesce()

    pos_coo = presence_csr.tocoo()
    pos_rows = torch.from_numpy(pos_coo.row.astype(np.int64)).to(dev)
    pos_cols = torch.from_numpy(pos_coo.col.astype(np.int64)).to(dev)
    n_edges = len(pos_rows)

    x_f = torch.from_numpy(food_init_feat.astype(np.float32)).to(dev)
    x_c = torch.from_numpy(comp_init_feat.astype(np.float32)).to(dev)

    model = BipartiteGAE(d_food_in=x_f.shape[1], d_comp_in=x_c.shape[1], d_h=d_h, dropout=0.2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    t0 = time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    model.train()
    for _ep in range(epochs):
        for _st in range(steps_per_epoch):
            opt.zero_grad(set_to_none=True)
            h_f, h_c = model.encode(x_f, x_c, A_sp, AT_sp)
            z_f = F.normalize(h_f, p=2, dim=-1, eps=1e-8)
            z_c = F.normalize(h_c, p=2, dim=-1, eps=1e-8)

            e_sel = torch.randint(0, n_edges, (min(edges_per_step, n_edges),), device=dev)
            pf = pos_rows[e_sel]
            pc = pos_cols[e_sel]
            nf = pf
            nc = torch.randint(0, V, (len(pf),), device=dev)

            pos_logits = (z_f[pf] * z_c[pc]).sum(dim=-1) * 8.0
            neg_logits = (z_f[nf] * z_c[nc]).sum(dim=-1) * 8.0
            loss = 0.5 * (
                F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))
                + F.binary_cross_entropy_with_logits(neg_logits, torch.zeros_like(neg_logits))
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        h_f, _ = model.encode(x_f, x_c, A_sp, AT_sp)
        emb = F.normalize(h_f, p=2, dim=-1, eps=1e-12).cpu().numpy().astype(np.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return emb, float(dt)


def build_bipartite_graph_baselines(
    dataset: FoodDataset,
    idf: np.ndarray,
    molformer_emb: np.ndarray,
    gae_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    save_cache: bool = True,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build NormBiAdj_SVD_d100, LightGCN_2Hop_d100, and BipartiteGAE_d128 (5 seeds)."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}
    A_tilde = build_symmetric_norm_bipartite_adj(dataset.presence_csr, idf)

    # 1. NormBiAdj_SVD_d100
    stem1 = "BipartiteGraph__NormBiAdj_SVD_d100__seed42"
    if save_cache and (cache_dir / f"{stem1}.npz").exists():
        E0, fids = load_opt_a_embedding(stem1, cache_dir=cache_dir)
        assert fids == dataset.food_ids
    else:
        t0 = time.perf_counter()
        eff_d = min(100, A_tilde.shape[0] - 1, A_tilde.shape[1] - 1)
        Z0 = TruncatedSVD(n_components=eff_d, random_state=42).fit_transform(A_tilde).astype(np.float32)
        E0 = l2_normalize(Z0)
        dt1 = time.perf_counter() - t0
        if save_cache:
            save_opt_a_embedding(stem1, E0, dataset.food_ids, meta={"fit_time_s": dt1}, cache_dir=cache_dir)
        logger.info("Built BipartiteGraph::NormBiAdj_SVD_d100 shape=%s in %.2fs", E0.shape, dt1)
    outputs[("BipartiteGraph", "NormBiAdj_SVD_d100", 42)] = E0

    # 2. LightGCN_2Hop_d100 (parameter-free 0-hop + 2-hop bipartite propagation)
    stem2 = "BipartiteGraph__LightGCN_2Hop_d100__seed42"
    if save_cache and (cache_dir / f"{stem2}.npz").exists():
        E_lgcn, fids = load_opt_a_embedding(stem2, cache_dir=cache_dir)
        assert fids == dataset.food_ids
    else:
        t0 = time.perf_counter()
        E_c1 = (A_tilde.T @ E0.astype(np.float64)).astype(np.float64)
        E_f2 = (A_tilde @ E_c1).astype(np.float32)
        E_lgcn = l2_normalize(0.5 * E0 + 0.5 * l2_normalize(E_f2)).astype(np.float32)
        dt2 = time.perf_counter() - t0
        if save_cache:
            save_opt_a_embedding(stem2, E_lgcn, dataset.food_ids, meta={"fit_time_s": dt2}, cache_dir=cache_dir)
        logger.info("Built BipartiteGraph::LightGCN_2Hop_d100 shape=%s in %.2fs", E_lgcn.shape, dt2)
    outputs[("BipartiteGraph", "LightGCN_2Hop_d100", 42)] = E_lgcn

    # 3. BipartiteGAE_d128 (5 seeds on GPU)
    for s in gae_seeds:
        stem_g = f"BipartiteGraph__BipartiteGAE_d128__seed{s}"
        if save_cache and (cache_dir / f"{stem_g}.npz").exists():
            E_g, fids = load_opt_a_embedding(stem_g, cache_dir=cache_dir)
            assert fids == dataset.food_ids
            outputs[("BipartiteGraph", "BipartiteGAE_d128", s)] = E_g
            continue
        E_g, dt_g = train_bipartite_gae(
            A_tilde=A_tilde,
            presence_csr=dataset.presence_csr,
            food_init_feat=E0,
            comp_init_feat=molformer_emb,
            d_h=128,
            epochs=60,
            seed=s,
        )
        outputs[("BipartiteGraph", "BipartiteGAE_d128", s)] = E_g
        if save_cache:
            save_opt_a_embedding(stem_g, E_g, dataset.food_ids, meta={"fit_time_s": dt_g}, cache_dir=cache_dir)
        logger.info("Trained BipartiteGraph::BipartiteGAE_d128 seed=%d shape=%s in %.2fs", s, E_g.shape, dt_g)

    return outputs


# ---------------------------------------------------------------------------
# Parallel Evaluation of All Block 1 Baselines
# ---------------------------------------------------------------------------


def _eval_opt_a_worker(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
    checkpoint_path: str,
) -> tuple[list[dict], dict]:
    cp = Path(checkpoint_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            cached = pickle.load(fh)
        return cached["probes"], cached["summary"]

    data = np.load(emb_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)
    fids = [str(x) for x in data["food_ids"].tolist()]
    assert fids == expected_food_ids

    p_rows = evaluate_probes(X, y_true, fam, var, seed, n_classes, n_splits=3, n_repeats=10, cv_random_state=42)
    df_p = pd.DataFrame(p_rows)
    lr = df_p[df_p["probe_type"] == "logreg"]
    knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]
    ret = evaluate_retrieval(X, y_true)
    c_rows = evaluate_spectral_cosine_with_ami(X, y_true, fam, var, seed, n_classes, k_values=(30,))
    c30 = c_rows[0]

    summary = {
        "model_family": fam,
        "variant": var,
        "model_key": f"{fam}::{var}",
        "seed": int(seed),
        "embedding_dim": int(X.shape[1]),
        "logreg_macro_f1": float(lr["macro_f1"].mean()),
        "logreg_weighted_f1": float(lr["weighted_f1"].mean()),
        "logreg_top3_acc": float(lr["top3_acc"].mean()),
        "knn_cosine_k5_macro_f1": float(knn5["macro_f1"].mean()),
        "loo_p_at_5": float(ret["p_at_5"]),
        "loo_r_at_10": float(ret["r_at_10"]),
        "loo_map": float(ret["map"]),
        "spectral_k30_ari": float(c30["ari"]),
        "spectral_k30_ami": float(c30["ami"]),
        "spectral_k30_nmi": float(c30["nmi"]),
        "spectral_k30_mapped_macro_f1": float(c30["mapped_macro_f1"]),
        "spectral_k30_silhouette": float(c30["silhouette"]),
    }

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"probes": p_rows, "summary": summary}, fh)
    tmp.replace(cp)
    return p_rows, summary


def evaluate_block1_baselines(
    dataset: FoodDataset,
    model_keys: list[tuple[str, str, int]],
    n_workers: int = 12,
    embeddings_dir: Path = OPT_A_EMBEDDINGS_DIR,
    eval_parts_dir: Path = OPT_A_EVAL_PARTS_DIR,
    out_summary_csv: Path = OPT_A_DIR / "baselines_opt_a_summary.csv",
    out_probes_csv: Path = OPT_A_DIR / "probes_opt_a.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    p_all: list[dict] = []
    s_all: list[dict] = []

    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), len(model_keys))) as ex:
        futs = {}
        for fam, var, seed in model_keys:
            stem = f"{fam}__{var}__seed{seed}"
            emb_p = embeddings_dir / f"{stem}.npz"
            cp = eval_parts_dir / f"{stem}.pkl"
            futs[
                ex.submit(
                    _eval_opt_a_worker, fam, var, seed, str(emb_p), dataset.food_ids,
                    dataset.y_true, dataset.n_classes, str(cp),
                )
            ] = stem
        for fut in as_completed(futs):
            pr, sr = fut.result()
            p_all.extend(pr)
            s_all.append(sr)
            logger.info("Evaluated Block 1 baseline %s (LogReg=%.4f, AMI=%.4f)", futs[fut], sr["logreg_macro_f1"], sr["spectral_k30_ami"])

    df_p = pd.DataFrame(p_all, columns=PROBES_COLUMNS)
    df_s_raw = pd.DataFrame(s_all)
    df_s = (
        df_s_raw.groupby(["model_family", "variant", "model_key", "embedding_dim"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            logreg_macro_f1=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1=("logreg_weighted_f1", "mean"),
            logreg_top3_acc=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1=("knn_cosine_k5_macro_f1", "mean"),
            loo_p_at_5=("loo_p_at_5", "mean"),
            loo_r_at_10=("loo_r_at_10", "mean"),
            loo_map=("loo_map", "mean"),
            spectral_k30_ari=("spectral_k30_ari", "mean"),
            spectral_k30_ami=("spectral_k30_ami", "mean"),
            spectral_k30_nmi=("spectral_k30_nmi", "mean"),
            spectral_k30_mapped_macro_f1=("spectral_k30_mapped_macro_f1", "mean"),
            spectral_k30_silhouette=("spectral_k30_silhouette", "mean"),
        )
        .sort_values("logreg_macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df_s.to_csv(out_summary_csv, index=False)
    df_p.to_csv(out_probes_csv, index=False)
    return df_s, df_p
