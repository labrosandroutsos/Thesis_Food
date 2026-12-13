"""Unified, bug-free evaluation suite for food embeddings.

Evaluates any aligned embedding matrix X of shape (N, D) across:
1. Unsupervised Clustering:
   - KMeans (k-means++, n_init=50, L2-normalized)
   - AgglomerativeClustering (ward Euclidean; complete & average on Euclidean and Cosine)
   - SpectralClustering (nearest_neighbors n in {10, 15, 20}; precomputed shifted cosine (1+S)/2)
   - DBSCAN (Euclidean standardized; Cosine unscaled)
   - Optional legacy diagnostic row: SpectralClustering(affinity='rbf', gamma=1.0) on BinaryPresence
   - Metrics: ARI, NMI (arithmetic), Hungarian Mapped Macro-F1/Precision/Recall explicitly averaged
     over ALL ground-truth classes (unmatched = 0.0), and Silhouette in clusterer's distance metric.
2. Supervised Representation Probes (zero leakage: scalers & models fit strictly per train fold):
   - RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42) -> 30 splits
   - LogisticRegression(max_iter=2000, class_weight='balanced', solver='newton-cg') with
     StandardScaler + inner StratifiedKFold(n_splits=2) tuning C in {0.01, 0.1, 1.0, 10.0}
   - KNeighborsClassifier(metric='cosine', n_neighbors in {3, 5, 10})
   - Metrics per fold: macro_f1, weighted_f1, top3_acc
3. Unsupervised Category Retrieval (Leave-One-Out Cosine):
   - Precision@5, Recall@10, MAP across all queries
4. Interpretability export:
   - Top-5 highest-attention compounds per taste view for representative foods from MVC_TasteFormer.
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
    top_k_accuracy_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity, euclidean_distances
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from food_embeddings.data import FoodDataset
from food_embeddings.utils import (
    CACHE_DIR,
    INTERPRETABILITY_DIR,
    RESULTS_DIR,
    TASTE_NAMES,
    ensure_dirs,
    l2_normalize,
)

logger = logging.getLogger(__name__)

EVAL_PARTS_CACHE_DIR = CACHE_DIR / "eval_parts"

CLUSTERING_COLUMNS = [
    "model_family",
    "variant",
    "seed",
    "algorithm",
    "metric_space",
    "k_requested",
    "k_actual",
    "noise_frac",
    "ari",
    "nmi",
    "mapped_macro_f1",
    "mapped_precision",
    "mapped_recall",
    "silhouette",
]

PROBES_COLUMNS = [
    "model_family",
    "variant",
    "seed",
    "probe_type",
    "fold_id",
    "macro_f1",
    "weighted_f1",
    "top3_acc",
]

RETRIEVAL_COLUMNS = [
    "model_family",
    "variant",
    "seed",
    "p_at_5",
    "r_at_10",
    "map",
]


def _exact_rowspace_projection(
    X_tr: np.ndarray,
    X_val: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Exact isometric projection onto rowspace(X_tr) via Gram eigendecomposition when D > N.

    Preserves all pairwise Euclidean distances, inner products, Ward linkage variance,
    KMeans objectives, and L2-regularized linear model optima (by the Representer Theorem)
    identically while reducing dimensionality from D to r <= N.
    """
    n, d = X_tr.shape
    if d <= n:
        return X_tr, X_val

    G = X_tr @ X_tr.T  # (n, n) symmetric PSD
    eigvals, U = np.linalg.eigh(G)
    max_ev = float(eigvals[-1]) if len(eigvals) > 0 else 0.0
    if max_ev <= 0.0:
        Z_tr = np.zeros((n, 1), dtype=np.float64)
        Z_val = np.zeros((len(X_val), 1), dtype=np.float64) if X_val is not None else None
        return Z_tr, Z_val

    tol = max(1e-12, 1e-12 * max_ev)
    mask = eigvals > tol
    s = np.sqrt(eigvals[mask])
    U_r = U[:, mask]
    Z_tr = U_r * s
    if X_val is None:
        return Z_tr, None
    Z_val = (X_val @ X_tr.T) @ (U_r / s)
    return Z_tr, Z_val


def hungarian_macro_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_true_classes: Optional[int] = None,
) -> tuple[float, float, float]:
    """Compute Hungarian-matched Macro-F1, Macro-Precision, Macro-Recall over ALL ground-truth classes.

    Noise points (y_pred == -1) are never matched as clusters, but still count in true class
    denominators so recall accurately reflects missed foods. Any ground-truth class left unmatched
    by linear_sum_assignment explicitly contributes 0.0 to precision, recall, and F1.

    Returns:
        (mapped_macro_f1, mapped_precision, mapped_recall)
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if n_true_classes is None:
        n_true_classes = int(y_true.max()) + 1 if len(y_true) > 0 else 0
    if n_true_classes == 0 or len(y_true) == 0:
        return 0.0, 0.0, 0.0

    # True class totals include ALL foods (including those labeled -1 / noise by DBSCAN)
    true_counts = np.bincount(y_true, minlength=n_true_classes).astype(np.float64)

    non_noise_mask = y_pred >= 0
    if not np.any(non_noise_mask):
        return 0.0, 0.0, 0.0

    pred_valid = y_pred[non_noise_mask]
    true_valid = y_true[non_noise_mask]
    unique_clusters, pred_inv = np.unique(pred_valid, return_inverse=True)
    n_clusters = len(unique_clusters)

    # Full (n_clusters x n_true_classes) contingency matrix
    contingency = np.zeros((n_clusters, n_true_classes), dtype=np.int64)
    np.add.at(contingency, (pred_inv, true_valid), 1)
    pred_counts = contingency.sum(axis=1).astype(np.float64)

    row_ind, col_ind = linear_sum_assignment(-contingency)

    prec = np.zeros(n_true_classes, dtype=np.float64)
    rec = np.zeros(n_true_classes, dtype=np.float64)
    f1 = np.zeros(n_true_classes, dtype=np.float64)

    for r, c in zip(row_ind, col_ind):
        tp = float(contingency[r, c])
        if tp > 0.0 and pred_counts[r] > 0.0 and true_counts[c] > 0.0:
            p = tp / pred_counts[r]
            re = tp / true_counts[c]
            prec[c] = p
            rec[c] = re
            f1[c] = (2.0 * p * re) / (p + re)

    return float(f1.mean()), float(prec.mean()), float(rec.mean())


def _safe_silhouette(
    X_or_dist: np.ndarray,
    labels: np.ndarray,
    metric: str,
) -> float:
    """Compute silhouette score safely in the clusterer's exact metric space."""
    labels = np.asarray(labels)
    valid_mask = labels >= 0
    if valid_mask.sum() < 3:
        return float("nan")
    y_v = labels[valid_mask]
    n_clusters = len(np.unique(y_v))
    if n_clusters < 2 or n_clusters >= len(y_v):
        return float("nan")
    try:
        if metric == "precomputed":
            D_sub = X_or_dist[np.ix_(valid_mask, valid_mask)]
            np.fill_diagonal(D_sub, 0.0)
            D_sub = np.maximum(D_sub, 0.0)
            return float(silhouette_score(D_sub, y_v, metric="precomputed"))
        return float(silhouette_score(X_or_dist[valid_mask], y_v, metric=metric))
    except Exception:
        return float("nan")


def _clustering_metrics_row(
    model_family: str,
    variant: str,
    seed: int,
    algorithm: str,
    metric_space: str,
    k_requested: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_true_classes: int,
    sil_input: np.ndarray,
    sil_metric: str,
) -> dict:
    y_pred = np.asarray(y_pred, dtype=np.int64)
    noise_frac = float((y_pred == -1).mean())
    non_noise = y_pred[y_pred >= 0]
    k_actual = int(len(np.unique(non_noise)))

    ari = float(adjusted_rand_score(y_true, y_pred))
    nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    mf1, mprec, mrec = hungarian_macro_metrics(y_true, y_pred, n_true_classes=n_true_classes)
    sil = _safe_silhouette(sil_input, y_pred, metric=sil_metric)

    return {
        "model_family": model_family,
        "variant": variant,
        "seed": int(seed),
        "algorithm": algorithm,
        "metric_space": metric_space,
        "k_requested": int(k_requested),
        "k_actual": k_actual,
        "noise_frac": noise_frac,
        "ari": ari,
        "nmi": nmi,
        "mapped_macro_f1": mf1,
        "mapped_precision": mprec,
        "mapped_recall": mrec,
        "silhouette": sil,
    }


def _tune_and_run_dbscan(
    D_mat: np.ndarray,
    min_samples: int = 5,
) -> np.ndarray:
    """Unsupervised k-distance quantile sweep for DBSCAN on a precomputed distance matrix."""
    n = D_mat.shape[0]
    k_idx = min(min_samples, max(1, n - 1))
    sorted_d = np.sort(D_mat, axis=1)
    k_dists = sorted_d[:, k_idx]
    pos_dists = k_dists[k_dists > 1e-12]
    if len(pos_dists) == 0:
        return np.full(n, -1, dtype=np.int64)

    quantiles = np.linspace(0.10, 0.90, 9)
    cand_eps = np.unique(np.quantile(pos_dists, quantiles))

    best_labels = None
    best_sil = -2.0

    for eps in cand_eps:
        if eps <= 0:
            continue
        labels = DBSCAN(eps=float(eps), min_samples=min_samples, metric="precomputed").fit_predict(D_mat)
        noise_frac = float((labels == -1).mean())
        k_act = len(np.unique(labels[labels >= 0]))
        if 2 <= k_act <= min(60, n - 1) and noise_frac < 0.90:
            sil = _safe_silhouette(D_mat, labels, metric="precomputed")
            if np.isfinite(sil) and sil > best_sil:
                best_sil = sil
                best_labels = labels

    if best_labels is None:
        med_eps = float(np.median(pos_dists))
        best_labels = DBSCAN(eps=med_eps, min_samples=min_samples, metric="precomputed").fit_predict(D_mat)
    return best_labels.astype(np.int64)


def evaluate_clustering(
    X: np.ndarray,
    y_true: np.ndarray,
    model_family: str,
    variant: str,
    seed: int,
    n_true_classes: Optional[int] = None,
    k_values: Iterable[int] = (10, 15, 20, 25, 30, 35),
    include_legacy_rbf_diagnostic: bool = False,
) -> list[dict]:
    """Run all specified clustering algorithms & k values on a single (N, D) embedding matrix."""
    X = np.asarray(X, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = X.shape[0]
    if n_true_classes is None:
        n_true_classes = int(y_true.max()) + 1

    # Filter k_values safely for small smoke-test datasets
    valid_ks = [int(k) for k in k_values if 2 <= int(k) < N]

    # Precompute representations & pairwise distance/affinity matrices once per embedding
    X_l2 = l2_normalize(X).astype(np.float64)
    D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D_cos, 0.0)
    S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(S_cos, 1.0)

    # Euclidean geometry: standardize low-dim mixed-scale features (e.g., DirectTasteSummary)
    # and use standardized distances for DBSCAN Euclidean
    X_std = StandardScaler().fit_transform(X).astype(np.float64)
    D_euc_std = np.maximum(euclidean_distances(X_std), 0.0)
    np.fill_diagonal(D_euc_std, 0.0)

    X_euc = X_std if "DirectTasteSummary" in variant else X.astype(np.float64)
    D_euc = np.maximum(euclidean_distances(X_euc), 0.0)
    np.fill_diagonal(D_euc, 0.0)

    # Exact isometric row-space coordinates when D >> N (e.g., BinaryPresence 55,747D -> <=683D)
    # Preserves all Euclidean/cosine distances, KMeans inertia, Ward linkage, and k-NN identically.
    X_l2_iso, _ = _exact_rowspace_projection(X_l2) if X_l2.shape[1] > max(1000, N) else (X_l2, None)
    X_euc_iso, _ = _exact_rowspace_projection(X_euc) if X_euc.shape[1] > max(1000, N) else (X_euc, None)

    rows: list[dict] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        for k in valid_ks:
            # 1. KMeans on L2-normalized vectors
            km_pred = KMeans(
                n_clusters=k, init="k-means++", n_init=50, random_state=42
            ).fit_predict(X_l2_iso)
            rows.append(
                _clustering_metrics_row(
                    model_family, variant, seed, "kmeans", "cosine_l2", k,
                    y_true, km_pred, n_true_classes, X_l2_iso, "euclidean",
                )
            )

            # 2. Agglomerative: Ward (Euclidean)
            ward_pred = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_euc_iso)
            rows.append(
                _clustering_metrics_row(
                    model_family, variant, seed, "agg_ward", "euclidean", k,
                    y_true, ward_pred, n_true_classes, D_euc, "precomputed",
                )
            )

            # 3. Agglomerative: Complete & Average (Euclidean and Cosine)
            for linkage in ("complete", "average"):
                euc_pred = AgglomerativeClustering(
                    n_clusters=k, metric="precomputed", linkage=linkage
                ).fit_predict(D_euc)
                rows.append(
                    _clustering_metrics_row(
                        model_family, variant, seed, f"agg_{linkage}", "euclidean", k,
                        y_true, euc_pred, n_true_classes, D_euc, "precomputed",
                    )
                )

                cos_pred = AgglomerativeClustering(
                    n_clusters=k, metric="precomputed", linkage=linkage
                ).fit_predict(D_cos)
                rows.append(
                    _clustering_metrics_row(
                        model_family, variant, seed, f"agg_{linkage}", "cosine", k,
                        y_true, cos_pred, n_true_classes, D_cos, "precomputed",
                    )
                )

            # 4. Spectral Clustering: nearest_neighbors (n in {10, 15, 20}) & precomputed shifted cosine
            for nn_k in (10, 15, 20):
                if nn_k >= N:
                    continue
                sp_nn = SpectralClustering(
                    n_clusters=k,
                    affinity="nearest_neighbors",
                    n_neighbors=nn_k,
                    assign_labels="kmeans",
                    random_state=42,
                ).fit_predict(X_l2_iso)
                rows.append(
                    _clustering_metrics_row(
                        model_family, variant, seed, f"spectral_nn{nn_k}", "cosine_l2", k,
                        y_true, sp_nn, n_true_classes, D_cos, "precomputed",
                    )
                )

            sp_cos = SpectralClustering(
                n_clusters=k,
                affinity="precomputed",
                assign_labels="kmeans",
                random_state=42,
            ).fit_predict(S_cos)
            rows.append(
                _clustering_metrics_row(
                    model_family, variant, seed, "spectral_cosine", "cosine", k,
                    y_true, sp_cos, n_true_classes, D_cos, "precomputed",
                )
            )

        # 5. DBSCAN: Euclidean (standardized) & Cosine (unscaled)
        db_euc = _tune_and_run_dbscan(D_euc_std, min_samples=5)
        rows.append(
            _clustering_metrics_row(
                model_family, variant, seed, "dbscan", "euclidean_std", -1,
                y_true, db_euc, n_true_classes, D_euc_std, "precomputed",
            )
        )

        db_cos = _tune_and_run_dbscan(D_cos, min_samples=5)
        rows.append(
            _clustering_metrics_row(
                model_family, variant, seed, "dbscan", "cosine", -1,
                y_true, db_cos, n_true_classes, D_cos, "precomputed",
            )
        )

        # 6. Explicit Legacy Bug-Audit Diagnostic Row (Spectral affinity='rbf', gamma=1.0 on BinaryPresence)
        if include_legacy_rbf_diagnostic and 30 < N:
            sp_legacy = SpectralClustering(
                n_clusters=30,
                affinity="rbf",
                gamma=1.0,
                assign_labels="kmeans",
                random_state=42,
            ).fit_predict(X.astype(np.float64))
            rows.append(
                _clustering_metrics_row(
                    model_family, variant, seed, "spectral_legacy_rbf_gamma1", "rbf_gamma1", 30,
                    y_true, sp_legacy, n_true_classes, D_euc, "precomputed",
                )
            )

    return rows


def _fit_predict_logreg_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    n_classes: int,
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
    inner_splits: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit StandardScaler + inner-CV-tuned LogisticRegression strictly on (X_tr, y_tr).

    Uses exact Representer-Theorem row-space projection when D > N_tr (yielding the
    mathematically identical L2-regularized multinomial logistic regression optimum) and
    warm-started `newton-cg` along ascending `C_grid` for exact, fast convergence.
    """
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float64)
    X_val_s = scaler.transform(X_val).astype(np.float64)

    # Exact Representer-Theorem row-space projection whenever D > N_tr
    X_tr_feat, X_val_feat = _exact_rowspace_projection(X_tr_s, X_val_s)

    # Determine safe inner CV split count
    _, counts = np.unique(y_tr, return_counts=True)
    eff_inner = min(inner_splits, int(counts.min()))

    best_C = C_grid[0]
    if len(C_grid) > 1 and eff_inner >= 2:
        inner_cv = StratifiedKFold(n_splits=eff_inner, shuffle=True, random_state=42)
        c_scores: dict[float, list[float]] = {c: [] for c in C_grid}
        for in_tr, in_va in inner_cv.split(X_tr_feat, y_tr):
            X_in_tr, X_in_va = _exact_rowspace_projection(
                X_tr_feat[in_tr], X_tr_feat[in_va]
            )
            y_in_tr = y_tr[in_tr]
            y_in_va = y_tr[in_va]
            clf_in = LogisticRegression(
                C=C_grid[0],
                solver="newton-cg",
                max_iter=2000,
                class_weight="balanced",
                random_state=42,
                warm_start=True,
            )
            for C in C_grid:
                clf_in.set_params(C=C)
                clf_in.fit(X_in_tr, y_in_tr)
                pred_in = clf_in.predict(X_in_va)
                c_scores[C].append(f1_score(y_in_va, pred_in, average="macro", zero_division=0))

        best_score = -1.0
        for C in C_grid:
            mean_sc = float(np.mean(c_scores[C]))
            if mean_sc > best_score:
                best_score = mean_sc
                best_C = C

    clf = LogisticRegression(
        C=best_C,
        solver="newton-cg",
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_tr_feat, y_tr)
    y_pred = clf.predict(X_val_feat)
    proba_raw = clf.predict_proba(X_val_feat)

    # Align predicted probabilities into full (N_val, n_classes) array
    proba_full = np.zeros((len(X_val), n_classes), dtype=np.float64)
    proba_full[:, clf.classes_] = proba_raw
    return y_pred, proba_full


def _safe_top3_accuracy(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> float:
    k = min(3, n_classes)
    if k < 2:
        return float((np.argmax(proba, axis=1) == y_true).mean())
    if k == n_classes:
        return 1.0
    return float(top_k_accuracy_score(y_true, proba, k=k, labels=np.arange(n_classes)))


def evaluate_probes(
    X: np.ndarray,
    y_true: np.ndarray,
    model_family: str,
    variant: str,
    seed: int,
    n_true_classes: Optional[int] = None,
    n_splits: int = 3,
    n_repeats: int = 10,
    cv_random_state: int = 42,
) -> list[dict]:
    """Run RepeatedStratifiedKFold (3x10=30 splits) Linear + Cosine k-NN probes with zero leakage."""
    X = np.asarray(X, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int64)
    if n_true_classes is None:
        n_true_classes = int(y_true.max()) + 1

    _, counts = np.unique(y_true, return_counts=True)
    min_count = int(counts.min())
    eff_splits = min(n_splits, min_count)
    if eff_splits < n_splits:
        logger.warning(
            "Smallest class has %d samples (< %d); falling back to n_splits=%d.",
            min_count,
            n_splits,
            eff_splits,
        )
    if eff_splits < 2:
        raise ValueError(f"Cannot run StratifiedKFold: minimum class count is {min_count} (< 2).")

    rskf = RepeatedStratifiedKFold(
        n_splits=eff_splits, n_repeats=n_repeats, random_state=cv_random_state
    )

    # Precompute pairwise cosine distance matrix once for fast exact Cosine k-NN across all 30 folds
    # Note: cosine distance depends only on individual row vectors (no cross-sample fitting -> zero leakage)
    X_l2 = l2_normalize(X)
    D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0).astype(np.float64)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_id, (tr_idx, val_idx) in enumerate(rskf.split(X, y_true)):
            y_tr = y_true[tr_idx]
            y_val = y_true[val_idx]

            # 1. LogisticRegression (StandardScaler + inner 2-fold C-tuning strictly inside train fold)
            lr_pred, lr_proba = _fit_predict_logreg_fold(
                X[tr_idx], y_tr, X[val_idx], n_classes=n_true_classes, inner_splits=2
            )
            rows.append(
                {
                    "model_family": model_family,
                    "variant": variant,
                    "seed": int(seed),
                    "probe_type": "logreg",
                    "fold_id": int(fold_id),
                    "macro_f1": float(f1_score(y_val, lr_pred, average="macro", zero_division=0)),
                    "weighted_f1": float(f1_score(y_val, lr_pred, average="weighted", zero_division=0)),
                    "top3_acc": _safe_top3_accuracy(y_val, lr_proba, n_true_classes),
                }
            )

            # 2. Cosine k-NN (k in {3, 5, 10})
            D_tr_val = D_cos[np.ix_(val_idx, tr_idx)]
            for k in (3, 5, 10):
                eff_k = min(k, len(tr_idx))
                knn = KNeighborsClassifier(n_neighbors=eff_k, metric="precomputed")
                # fit on dummy square train distances only to register y_tr, then predict with D_tr_val
                knn.fit(D_cos[np.ix_(tr_idx, tr_idx)], y_tr)
                knn_pred = knn.predict(D_tr_val)
                proba_raw = knn.predict_proba(D_tr_val)
                proba_full = np.zeros((len(val_idx), n_true_classes), dtype=np.float64)
                proba_full[:, knn.classes_] = proba_raw
                rows.append(
                    {
                        "model_family": model_family,
                        "variant": variant,
                        "seed": int(seed),
                        "probe_type": f"knn_cosine_k{k}",
                        "fold_id": int(fold_id),
                        "macro_f1": float(f1_score(y_val, knn_pred, average="macro", zero_division=0)),
                        "weighted_f1": float(f1_score(y_val, knn_pred, average="weighted", zero_division=0)),
                        "top3_acc": _safe_top3_accuracy(y_val, proba_full, n_true_classes),
                    }
                )

    return rows


def evaluate_retrieval(
    X: np.ndarray,
    y_true: np.ndarray,
) -> dict[str, float]:
    """Leave-One-Out Cosine category retrieval: Precision@5, Recall@10, and MAP across all N queries."""
    X_l2 = l2_normalize(X)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = len(y_true)
    S = (X_l2.astype(np.float64) @ X_l2.astype(np.float64).T)
    np.fill_diagonal(S, -np.inf)  # exclude self

    p5_list = np.zeros(N, dtype=np.float64)
    r10_list = np.zeros(N, dtype=np.float64)
    ap_list = np.zeros(N, dtype=np.float64)

    for i in range(N):
        order = np.argsort(-S[i])[:-1]  # all N-1 other foods, descending cosine similarity
        rel = (y_true[order] == y_true[i]).astype(np.float64)
        n_rel = int(rel.sum())
        if n_rel == 0:
            continue

        k5 = min(5, len(rel))
        k10 = min(10, len(rel))
        p5_list[i] = rel[:k5].sum() / float(k5)
        r10_list[i] = rel[:k10].sum() / float(n_rel)

        # Average Precision
        rel_positions = np.flatnonzero(rel > 0.5)
        cum_rel = np.arange(1, len(rel_positions) + 1, dtype=np.float64)
        prec_at_pos = cum_rel / (rel_positions.astype(np.float64) + 1.0)
        ap_list[i] = prec_at_pos.mean()

    return {
        "p_at_5": float(p5_list.mean()),
        "r_at_10": float(r10_list.mean()),
        "map": float(ap_list.mean()),
    }


def export_top_attended_compounds(
    dataset: FoodDataset,
    attention_weights: np.ndarray,
    view_indices: np.ndarray,
    view_pad_masks: np.ndarray,
    use_global_token: bool = True,
    top_n: int = 5,
    out_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Export top-5 highest-attention compounds per taste view for representative foods.

    Selects recognizable representative foods spanning diverse FlavorDB2 categories
    (Fruit, Beverage, Spice, Meat, Berry, Dairy, Vegetable, Fish, Herb, Nut).
    """
    ensure_dirs()
    if out_path is None:
        out_path = INTERPRETABILITY_DIR / "top_attended_compounds.csv"

    preferred_foods = [
        # Fruits & Berries
        "Apple", "Banana", "Orange", "Strawberry", "Blueberry", "Lemon",
        # Beverages
        "Coffee", "Green tea", "Red wine", "Beer", "Black tea",
        # Spices & Herbs
        "Black pepper", "Cinnamon", "Garlic", "Ginger", "Clove", "Basil",
        # Meats, Fish & Dairy
        "Beef", "Chicken", "Pork", "Salmon", "Cheddar cheese", "Milk",
        # Vegetables & Nuts
        "Tomato", "Broccoli", "Onion", "Almond", "Peanut",
    ]
    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    selected_indices: list[int] = [fid_to_idx[f] for f in preferred_foods if f in fid_to_idx]

    # Ensure at least 2 foods from Fruit, Beverage, Spice, Meat (or fallback to largest classes in smoke tests)
    if len(selected_indices) < 8:
        seen_cats: dict[str, int] = {}
        for i, cat in enumerate(dataset.categories):
            if i in selected_indices:
                continue
            if seen_cats.get(cat, 0) < 2:
                selected_indices.append(i)
                seen_cats[cat] = seen_cats.get(cat, 0) + 1
            if len(selected_indices) >= min(16, dataset.n_foods):
                break

    rows = []
    for f_idx in selected_indices:
        fid = dataset.food_ids[f_idx]
        cat = dataset.categories[f_idx]
        for t, t_name in enumerate(TASTE_NAMES):
            attn = attention_weights[f_idx, t]  # (K+1,) or (K,)
            pad = view_pad_masks[f_idx, t]  # (K,)
            c_idx = view_indices[f_idx, t]  # (K,)

            if use_global_token:
                global_w = float(attn[0])
                comp_attn = attn[1:]
            else:
                global_w = 0.0
                comp_attn = attn

            valid_pos = np.flatnonzero(~pad)
            if len(valid_pos) == 0:
                continue
            top_pos = valid_pos[np.argsort(-comp_attn[valid_pos])[:top_n]]
            for rank_i, pos in enumerate(top_pos, start=1):
                cid_i = int(c_idx[pos])
                p = dataset.taste_probs[cid_i]
                rows.append(
                    {
                        "food_id": fid,
                        "category": cat,
                        "taste_view": t_name,
                        "rank_in_view": rank_i,
                        "compound_id": dataset.compound_ids[cid_i],
                        "compound_name": dataset.compound_names[cid_i],
                        "parent_smiles": dataset.parent_smiles[cid_i],
                        "p_bitter": float(p[0]),
                        "p_sweet": float(p[1]),
                        "p_umami": float(p[2]),
                        "p_other": float(p[3]),
                        "attention_weight": float(comp_attn[pos]),
                        "global_token_weight": global_w,
                    }
                )

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Exported %d interpretability rows to %s", len(df), out_path)
    return df


def _eval_worker_init() -> None:
    """Keep BLAS/OpenMP single-threaded inside each worker process to avoid thread contention."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _evaluate_single_representation(
    fam: str,
    var: str,
    seed: int,
    X: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    k_values: tuple[int, ...],
    n_splits: int,
    n_repeats: int,
    include_legacy_rbf_diagnostic: bool,
    checkpoint_path: Optional[Path] = None,
) -> tuple[list[dict], list[dict], dict]:
    """Evaluate a single (fam, var, seed) embedding and optionally checkpoint to disk."""
    if checkpoint_path is not None and checkpoint_path.exists():
        with open(checkpoint_path, "rb") as fh:
            cached = pickle.load(fh)
        return cached["clustering"], cached["probes"], cached["retrieval"]

    do_legacy = include_legacy_rbf_diagnostic and (var == "BinaryPresence")
    c_rows = evaluate_clustering(
        X=X,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        k_values=k_values,
        include_legacy_rbf_diagnostic=do_legacy,
    )
    p_rows = evaluate_probes(
        X=X,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        n_splits=n_splits,
        n_repeats=n_repeats,
    )
    ret = evaluate_retrieval(X, y_true)
    r_row = {
        "model_family": fam,
        "variant": var,
        "seed": int(seed),
        **ret,
    }

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = checkpoint_path.with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as fh:
            pickle.dump({"clustering": c_rows, "probes": p_rows, "retrieval": r_row}, fh)
        tmp_path.replace(checkpoint_path)

    return c_rows, p_rows, r_row


def _eval_worker_task(payload: tuple) -> tuple[tuple[str, str, int], list[dict], list[dict], dict]:
    fam, var, seed, X, y_true, n_classes, k_values, n_splits, n_repeats, include_legacy, ckpt_path = payload
    c_rows, p_rows, r_row = _evaluate_single_representation(
        fam=fam,
        var=var,
        seed=seed,
        X=X,
        y_true=y_true,
        n_classes=n_classes,
        k_values=k_values,
        n_splits=n_splits,
        n_repeats=n_repeats,
        include_legacy_rbf_diagnostic=include_legacy,
        checkpoint_path=ckpt_path,
    )
    return (fam, var, seed), c_rows, p_rows, r_row


def evaluate_all_models(
    embeddings_dict: dict[tuple[str, str, int], np.ndarray],
    dataset: FoodDataset,
    results_dir: Path = RESULTS_DIR,
    k_values: Iterable[int] = (10, 15, 20, 25, 30, 35),
    n_splits: int = 3,
    n_repeats: int = 10,
    include_legacy_rbf_diagnostic: bool = True,
    n_workers: int = 1,
    checkpoint_dir: Optional[Path] = None,
    write_csvs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all representations (optionally in parallel & checkpointed) and write CSV summaries."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    y_true = dataset.y_true
    n_classes = dataset.n_classes
    k_tuple = tuple(int(k) for k in k_values)
    ordered_keys = list(embeddings_dict.keys())
    total = len(ordered_keys)

    for key in ordered_keys:
        X = embeddings_dict[key]
        assert X.shape[0] == dataset.n_foods, (
            f"Row mismatch for {key}: {X.shape[0]} vs {dataset.n_foods}"
        )
        assert np.isfinite(X).all(), f"Non-finite values in embedding {key}"

    results_by_key: dict[tuple[str, str, int], tuple[list[dict], list[dict], dict]] = {}

    # Separate already-checkpointed representations from pending work
    pending_payloads = []
    for key in ordered_keys:
        fam, var, seed = key
        ckpt_path = (
            checkpoint_dir / f"{fam}__{var}__seed{seed}.pkl" if checkpoint_dir is not None else None
        )
        if ckpt_path is not None and ckpt_path.exists():
            with open(ckpt_path, "rb") as fh:
                cached = pickle.load(fh)
            results_by_key[key] = (cached["clustering"], cached["probes"], cached["retrieval"])
        else:
            pending_payloads.append(
                (
                    fam,
                    var,
                    seed,
                    embeddings_dict[key],
                    y_true,
                    n_classes,
                    k_tuple,
                    n_splits,
                    n_repeats,
                    include_legacy_rbf_diagnostic,
                    ckpt_path,
                )
            )

    if results_by_key:
        logger.info("Loaded %d/%d already-checkpointed evaluations.", len(results_by_key), total)

    if pending_payloads:
        if n_workers <= 1 or len(pending_payloads) == 1:
            done_count = len(results_by_key)
            for payload in pending_payloads:
                fam, var, seed, X = payload[0], payload[1], payload[2], payload[3]
                done_count += 1
                logger.info(
                    "[%d/%d] Evaluating %s | %s (seed=%d, dim=%d)...",
                    done_count,
                    total,
                    fam,
                    var,
                    seed,
                    X.shape[1],
                )
                key, c_rows, p_rows, r_row = _eval_worker_task(payload)
                results_by_key[key] = (c_rows, p_rows, r_row)
        else:
            eff_workers = min(n_workers, len(pending_payloads))
            logger.info(
                "Evaluating %d pending representations across %d worker processes...",
                len(pending_payloads),
                eff_workers,
            )
            done_count = len(results_by_key)
            with ProcessPoolExecutor(max_workers=eff_workers, initializer=_eval_worker_init) as ex:
                fut_to_key = {
                    ex.submit(_eval_worker_task, payload): (payload[0], payload[1], payload[2], payload[3].shape[1])
                    for payload in pending_payloads
                }
                for fut in as_completed(fut_to_key):
                    fam, var, seed, dim = fut_to_key[fut]
                    key, c_rows, p_rows, r_row = fut.result()
                    results_by_key[key] = (c_rows, p_rows, r_row)
                    done_count += 1
                    logger.info(
                        "[%d/%d] Done %s | %s (seed=%d, dim=%d) | LOO MAP=%.4f",
                        done_count,
                        total,
                        fam,
                        var,
                        seed,
                        dim,
                        r_row["map"],
                    )

    clustering_rows: list[dict] = []
    probes_rows: list[dict] = []
    retrieval_rows: list[dict] = []
    for key in ordered_keys:
        c_rows, p_rows, r_row = results_by_key[key]
        clustering_rows.extend(c_rows)
        probes_rows.extend(p_rows)
        retrieval_rows.append(r_row)

    df_clust = pd.DataFrame(clustering_rows, columns=CLUSTERING_COLUMNS)
    df_probes = pd.DataFrame(probes_rows, columns=PROBES_COLUMNS)
    df_ret = pd.DataFrame(retrieval_rows, columns=RETRIEVAL_COLUMNS)

    if write_csvs:
        df_clust.to_csv(results_dir / "clustering_summary.csv", index=False)
        df_probes.to_csv(results_dir / "probes_summary.csv", index=False)
        df_ret.to_csv(results_dir / "retrieval_summary.csv", index=False)
        logger.info(
            "Wrote evaluation summaries to %s (clustering=%d, probes=%d, retrieval=%d rows).",
            results_dir,
            len(df_clust),
            len(df_probes),
            len(df_ret),
        )
    return df_clust, df_probes, df_ret
