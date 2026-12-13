"""Phase 3 Block 1: Nadeau & Bengio Corrected Statistics, Bayesian Correlated t-Test,
and Single-Partition AMI Clustering Re-Evaluation.

Strictly isolated under `results/phase3/`; never modifies Phase 2 or Phase 2.5 files.
"""

from __future__ import annotations

import json
import logging
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

# Set single-threaded BLAS BEFORE NumPy/SciPy imports (critical for Windows spawn workers!)
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity, euclidean_distances
from sklearn.preprocessing import StandardScaler

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import (
    _exact_rowspace_projection,
    _safe_silhouette,
    _tune_and_run_dbscan,
    hungarian_macro_metrics,
)
from food_embeddings.ablations_and_controls import PHASE3_AMI_PARTS_DIR, PHASE3_DIR
from food_embeddings.stats import holm_bonferroni
from food_embeddings.utils import l2_normalize

logger = logging.getLogger(__name__)

PHASE3_STATS_ANCHORS = (
    "Baseline::TFIDF_SVD_d100",
    "MolEncoder::MoLFormer_IDFTastePool",
    "Transformer::MVC_TasteFormer_v2_NoGate_d256",
    "Transformer::MVC_TasteFormer_v2_d256",
)

KEY_CONTENDERS = (
    "Baseline::BinaryPresence",
    "Baseline::DirectTasteSummary_17D",
    "Baseline::AnnotationDensity_1D",
    "Baseline::TFIDF_SVD_d30",
    "Baseline::TFIDF_SVD_d50",
    "Baseline::TFIDF_SVD_d75",
    "Baseline::TFIDF_SVD_d100",
    "Baseline::TFIDF_SVD_d200",
    "Baseline::TFIDF_SVD_d512",
    "Baseline::TasteWeighted_TFIDF_SVD_d30",
    "Baseline::TasteWeighted_TFIDF_SVD_d50",
    "Baseline::TasteWeighted_TFIDF_SVD_d75",
    "Baseline::TasteWeighted_TFIDF_SVD_d100",
    "Baseline::TasteWeighted_TFIDF_PerViewSVD_d100",
    "CBOW::fixed_order_d100_w10_sum",
    "CBOW::fixed_order_d100_w10_taste_weighted",
    "CBOW::taste_ranked_d150_w10_sum",
    "CBOW::taste_ranked_d100_w10_taste_weighted",
    "MolEncoder::ChemBERTa_MeanPool",
    "MolEncoder::ChemBERTa_TasteWeightedPool",
    "MolEncoder::ChemBERTa_IDFPool",
    "MolEncoder::ChemBERTa_IDFTastePool",
    "MolEncoder::ChemBERTa_IDFTastePool_PCA200",
    "MolEncoder::MoLFormer_MeanPool",
    "MolEncoder::MoLFormer_TasteWeightedPool",
    "MolEncoder::MoLFormer_IDFPool",
    "MolEncoder::MoLFormer_IDFTastePool",
    "MolEncoder::MoLFormer_IDFTastePool_PCA100",
    "MolEncoder::MoLFormer_RandomSimplex4View",
    "MolEncoder::MoLFormer_RandomSimplex4View_PCA100",
    "MolEncoder::MoLFormer_IDFRandomSimplex4View",
    "MolEncoder::MoLFormer_IDFRandomSimplex4View_PCA100",
    "MolEncoder::MoLFormer_PhysChem4View",
    "MolEncoder::MoLFormer_PhysChem4View_PCA100",
    "MolEncoder::MoLFormer_IDFPhysChem4View",
    "MolEncoder::MoLFormer_IDFPhysChem4View_PCA100",
    "Transformer::SetTransformer_SingleView",
    "Transformer::MVC_TasteFormer_K64",
    "Transformer::MVC_TasteFormer_MoLFormer_K64",
    "Transformer::MVC_TasteFormer_NoRankPE",
    "Transformer::MVC_TasteFormer_v2_d256",
    "Transformer::MVC_TasteFormer_v2_d128",
    "Transformer::MVC_TasteFormer_v2_ChemBERTa_d256",
    "Transformer::MVC_TasteFormer_v2_NoGate_d256",
    "Transformer::MVC_LOO_d128",
    "Transformer::MVC_LOO_d512",
    "Transformer::MVC_LOO_RawP",
    "Transformer::MVC_LOO_DotPMA_Unscaled",
    "Transformer::MVC_LOO_DotPMA_TempMatched",
    "Transformer::MVC_LOO_PlusRankPE",
    "Transformer::MVC_LOO_ChemBERTa",
    "Fusion::TFIDF100_MoLFormerIDFTastePCA100_Concat200",
    "Fusion::TFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
    "Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_Concat200",
    "Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
    "Fusion::TFIDF100_MVCv2_d128_Concat228",
    "Fusion::TFIDF100_MVCv2_d128_JointPCA100",
)

TOP_MODELS_BY_K = (
    "Baseline::BinaryPresence",
    "Baseline::AnnotationDensity_1D",
    "Baseline::TFIDF_SVD_d50",
    "Baseline::TFIDF_SVD_d75",
    "Baseline::TFIDF_SVD_d100",
    "Baseline::TasteWeighted_TFIDF_SVD_d100",
    "CBOW::fixed_order_d100_w10_taste_weighted",
    "CBOW::taste_ranked_d150_w10_sum",
    "MolEncoder::ChemBERTa_IDFTastePool",
    "MolEncoder::MoLFormer_MeanPool",
    "MolEncoder::MoLFormer_IDFTastePool",
    "MolEncoder::MoLFormer_IDFTastePool_PCA100",
    "MolEncoder::MoLFormer_IDFPhysChem4View",
    "MolEncoder::MoLFormer_IDFRandomSimplex4View",
    "Transformer::MVC_TasteFormer_K64",
    "Transformer::MVC_TasteFormer_v2_NoGate_d256",
    "Transformer::MVC_TasteFormer_v2_d256",
    "Transformer::MVC_LOO_DotPMA_TempMatched",
    "Fusion::TFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
    "Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
)

AMI_CLUSTERING_COLUMNS = [
    "model_family",
    "variant",
    "seed",
    "algorithm",
    "metric_space",
    "k_requested",
    "k_actual",
    "noise_frac",
    "ari",
    "ami",
    "nmi",
    "mapped_macro_f1",
    "mapped_precision",
    "mapped_recall",
    "silhouette",
    "cosine_silhouette",
]


# ---------------------------------------------------------------------------
# Section 3.1: Nadeau & Bengio (2003) + Benavoli et al. (2017) Bayesian Test
# ---------------------------------------------------------------------------


def nadeau_bengio_and_bayesian_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    test_train_ratio: float = 0.5,
    ropes: tuple[float, ...] = (0.01, 0.005),
) -> dict:
    """Compute Nadeau & Bengio corrected resampled t-test and Benavoli Bayesian correlated t-test.

    Args:
        scores_a: (J,) fold-level scores for Model A (anchor).
        scores_b: (J,) fold-level scores for Model B (contender).
        test_train_ratio: n_test / n_train (0.5 for 3-fold CV).
        ropes: symmetric ROPE half-widths (default 0.01 and 0.005).

    Returns:
        Dictionary with d_bar, se_nb, t_nb, df, p_nb, and Bayesian posterior probabilities
        for each ROPE width.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) < 2:
        raise ValueError(f"Expected 1D equal-length arrays with J>=2, got {a.shape} and {b.shape}")

    J = len(a)
    df = J - 1
    d = a - b
    d_bar = float(np.mean(d))
    var_d = float(np.var(d, ddof=1))
    se_nb = float(np.sqrt((1.0 / float(J) + float(test_train_ratio)) * var_d))

    bayes_res: dict[str, dict[str, float]] = {}

    if se_nb <= 1e-15:
        if abs(d_bar) <= 1e-15:
            t_nb = 0.0
            p_nb = 1.0
        else:
            t_nb = float(np.sign(d_bar) * np.inf)
            p_nb = 0.0
        for eps in ropes:
            if d_bar > eps:
                p_gt, p_rope, p_lt = 1.0, 0.0, 0.0
            elif d_bar < -eps:
                p_gt, p_rope, p_lt = 0.0, 0.0, 1.0
            else:
                p_gt, p_rope, p_lt = 0.0, 1.0, 0.0
            bayes_res[f"rope_{eps:.3f}"] = {
                "rope": float(eps),
                "p_a_gt_b": p_gt,
                "p_rope": p_rope,
                "p_b_gt_a": p_lt,
            }
    else:
        t_nb = float(d_bar / se_nb)
        p_nb = float(2.0 * student_t.sf(abs(t_nb), df=df))
        for eps in ropes:
            cdf_neg = float(student_t.cdf(-eps, df=df, loc=d_bar, scale=se_nb))
            cdf_pos = float(student_t.cdf(eps, df=df, loc=d_bar, scale=se_nb))
            p_b_gt_a = cdf_neg
            p_rope = max(0.0, cdf_pos - cdf_neg)
            p_a_gt_b = float(student_t.sf(eps, df=df, loc=d_bar, scale=se_nb))
            # Normalize tiny floating-point drift while preserving exact simplex sum = 1.0
            total = p_a_gt_b + p_rope + p_b_gt_a
            p_a_gt_b /= total
            p_rope /= total
            p_b_gt_a /= total
            bayes_res[f"rope_{eps:.3f}"] = {
                "rope": float(eps),
                "p_a_gt_b": float(p_a_gt_b),
                "p_rope": float(p_rope),
                "p_b_gt_a": float(p_b_gt_a),
            }

    return {
        "n_folds": int(J),
        "df": int(df),
        "mean_a": float(np.mean(a)),
        "std_a": float(np.std(a, ddof=1)),
        "mean_b": float(np.mean(b)),
        "std_b": float(np.std(b, ddof=1)),
        "mean_diff_a_minus_b": d_bar,
        "sd_diff": float(np.sqrt(var_d)),
        "se_nb": se_nb,
        "t_nb": t_nb,
        "p_nb": p_nb,
        "a_better": bool(d_bar > 0.0),
        "bayesian": bayes_res,
    }


def run_nadeau_bengio_suite(
    probes_df: pd.DataFrame,
    out_json: Path = PHASE3_DIR / "stats_nadeau_bengio.json",
    out_key_pairs_csv: Path = PHASE3_DIR / "stats_nadeau_bengio_key_pairs.csv",
    anchors: tuple[str, ...] = PHASE3_STATS_ANCHORS,
    test_train_ratio: float = 0.5,
) -> tuple[dict, pd.DataFrame]:
    """Run Nadeau & Bengio + Bayesian correlated t-tests across all 4 anchors and key probe metrics."""
    df = probes_df.copy()
    df["model_key"] = df["model_family"].astype(str) + "::" + df["variant"].astype(str)

    all_models = sorted(df["model_key"].unique().tolist())
    n_folds = int(df["fold_id"].nunique())

    probe_metric_specs = [
        ("logreg", "macro_f1"),
        ("logreg", "weighted_f1"),
        ("logreg", "top3_acc"),
        ("knn_cosine_k5", "macro_f1"),
    ]

    report: dict = {
        "method": "Nadeau & Bengio (2003) corrected resampled t-test + Benavoli et al. (2017) Bayesian correlated t-test",
        "test_train_ratio": float(test_train_ratio),
        "ropes": [0.01, 0.005],
        "anchors": list(anchors),
        "n_models": len(all_models),
        "n_folds": n_folds,
        "models": all_models,
        "results": {},
    }

    flat_rows: list[dict] = []
    key_set = set(KEY_CONTENDERS)

    for probe_type, metric in probe_metric_specs:
        sub = df[df["probe_type"] == probe_type]
        if sub.empty:
            continue
        # Step 1: average across seeds within each fold_id first!
        piv = (
            sub.groupby(["fold_id", "model_key"])[metric]
            .mean()
            .unstack("model_key")
            .dropna(axis=1, how="any")
        )
        models_present = sorted(piv.columns.tolist())

        summaries = {
            m: {
                "mean": float(piv[m].mean()),
                "std": float(piv[m].std(ddof=1)),
                "median": float(piv[m].median()),
            }
            for m in models_present
        }

        pairwise_by_anchor: dict[str, dict] = {}
        for anchor in anchors:
            if anchor not in piv.columns:
                logger.warning("Anchor %s not found in probes for %s/%s; skipping.", anchor, probe_type, metric)
                continue
            scores_a = piv[anchor].to_numpy(dtype=np.float64)
            raw_pvals: dict[str, float] = {}
            anchor_results: dict[str, dict] = {}

            for other in models_present:
                if other == anchor:
                    continue
                scores_b = piv[other].to_numpy(dtype=np.float64)
                res = nadeau_bengio_and_bayesian_test(
                    scores_a, scores_b, test_train_ratio=test_train_ratio, ropes=(0.01, 0.005)
                )
                raw_pvals[other] = res["p_nb"]
                anchor_results[other] = res

            adj_p = holm_bonferroni(raw_pvals)
            for other, p_holm in adj_p.items():
                anchor_results[other]["p_nb_holm"] = float(p_holm)
                anchor_results[other]["sig_raw_0_05"] = bool(anchor_results[other]["p_nb"] < 0.05)
                anchor_results[other]["sig_holm_0_05"] = bool(p_holm < 0.05)

                if other in key_set:
                    r01 = anchor_results[other]["bayesian"]["rope_0.010"]
                    r005 = anchor_results[other]["bayesian"]["rope_0.005"]
                    flat_rows.append(
                        {
                            "probe_type": probe_type,
                            "metric": metric,
                            "anchor_A": anchor,
                            "contender_B": other,
                            "mean_A": anchor_results[other]["mean_a"],
                            "mean_B": anchor_results[other]["mean_b"],
                            "diff_A_minus_B": anchor_results[other]["mean_diff_a_minus_b"],
                            "se_nb": anchor_results[other]["se_nb"],
                            "t_nb": anchor_results[other]["t_nb"],
                            "p_nb": anchor_results[other]["p_nb"],
                            "p_nb_holm": float(p_holm),
                            "sig_raw_0_05": anchor_results[other]["sig_raw_0_05"],
                            "sig_holm_0_05": anchor_results[other]["sig_holm_0_05"],
                            "p_A_gt_B_rope01": r01["p_a_gt_b"],
                            "p_ROPE_rope01": r01["p_rope"],
                            "p_B_gt_A_rope01": r01["p_b_gt_a"],
                            "p_A_gt_B_rope005": r005["p_a_gt_b"],
                            "p_ROPE_rope005": r005["p_rope"],
                            "p_B_gt_A_rope005": r005["p_b_gt_a"],
                        }
                    )

            pairwise_by_anchor[anchor] = anchor_results

        report["results"].setdefault(probe_type, {})[metric] = {
            "model_summaries": summaries,
            "pairwise_by_anchor": pairwise_by_anchor,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    df_flat = pd.DataFrame(flat_rows).sort_values(
        ["probe_type", "metric", "anchor_A", "mean_B"], ascending=[True, True, True, False]
    ).reset_index(drop=True)
    df_flat.to_csv(out_key_pairs_csv, index=False)
    logger.info(
        "Saved Nadeau-Bengio & Bayesian stats to %s and %d key-pair rows to %s",
        out_json, len(df_flat), out_key_pairs_csv,
    )
    return report, df_flat


# ---------------------------------------------------------------------------
# Section 3.2: AMI & Strict Single-Partition Clustering Re-Evaluation
# ---------------------------------------------------------------------------


def _ami_metrics_row(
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
    D_cos: np.ndarray,
) -> dict:
    y_pred = np.asarray(y_pred, dtype=np.int64)
    noise_frac = float((y_pred == -1).mean())
    non_noise = y_pred[y_pred >= 0]
    k_actual = int(len(np.unique(non_noise)))

    ari = float(adjusted_rand_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    mf1, mprec, mrec = hungarian_macro_metrics(y_true, y_pred, n_true_classes=n_true_classes)
    sil = _safe_silhouette(sil_input, y_pred, metric=sil_metric)
    cos_sil = _safe_silhouette(D_cos, y_pred, metric="precomputed")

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
        "ami": ami,
        "nmi": nmi,
        "mapped_macro_f1": mf1,
        "mapped_precision": mprec,
        "mapped_recall": mrec,
        "silhouette": sil,
        "cosine_silhouette": cos_sil,
    }


def evaluate_clustering_with_ami(
    X: np.ndarray,
    y_true: np.ndarray,
    model_family: str,
    variant: str,
    seed: int,
    n_true_classes: Optional[int] = None,
    k_values: Iterable[int] = (10, 15, 20, 25, 30, 35),
) -> list[dict]:
    """Exact calibrated clustering suite from food_embeddings/evaluation.py augmented with AMI + cosine_silhouette."""
    X = np.asarray(X, dtype=np.float32)
    y_true = np.asarray(y_true, dtype=np.int64)
    N, D = X.shape
    if n_true_classes is None:
        n_true_classes = int(y_true.max()) + 1

    valid_ks = [int(k) for k in k_values if 2 <= int(k) < N]

    # Standardize for mixed-scale / 1D features
    X_std = StandardScaler().fit_transform(X).astype(np.float64)
    D_euc_std = np.maximum(euclidean_distances(X_std), 0.0)
    np.fill_diagonal(D_euc_std, 0.0)

    is_1d = (D == 1)
    # For 1D scalar features (AnnotationDensity_1D), standardize before cosine -> sign-only behavior
    X_for_cos = X_std if is_1d else X.astype(np.float64)
    X_l2 = l2_normalize(X_for_cos).astype(np.float64)
    D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D_cos, 0.0)
    S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0).astype(np.float64)
    np.fill_diagonal(S_cos, 1.0)

    X_euc = X_std if ("DirectTasteSummary" in variant or is_1d) else X.astype(np.float64)
    D_euc = np.maximum(euclidean_distances(X_euc), 0.0)
    np.fill_diagonal(D_euc, 0.0)

    X_l2_iso, _ = _exact_rowspace_projection(X_l2) if X_l2.shape[1] > max(1000, N) else (X_l2, None)
    X_euc_iso, _ = _exact_rowspace_projection(X_euc) if X_euc.shape[1] > max(1000, N) else (X_euc, None)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in valid_ks:
            # 1. KMeans on L2-normalized vectors
            km_pred = KMeans(n_clusters=k, init="k-means++", n_init=50, random_state=42).fit_predict(X_l2_iso)
            rows.append(
                _ami_metrics_row(
                    model_family, variant, seed, "kmeans", "cosine_l2", k,
                    y_true, km_pred, n_true_classes, X_l2_iso, "euclidean", D_cos,
                )
            )

            # 2. Agglomerative: Ward (Euclidean)
            ward_pred = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_euc_iso)
            rows.append(
                _ami_metrics_row(
                    model_family, variant, seed, "agg_ward", "euclidean", k,
                    y_true, ward_pred, n_true_classes, D_euc, "precomputed", D_cos,
                )
            )

            # 3. Agglomerative: Complete & Average (Euclidean & Cosine)
            for linkage in ("complete", "average"):
                euc_pred = AgglomerativeClustering(
                    n_clusters=k, metric="precomputed", linkage=linkage
                ).fit_predict(D_euc)
                rows.append(
                    _ami_metrics_row(
                        model_family, variant, seed, f"agg_{linkage}", "euclidean", k,
                        y_true, euc_pred, n_true_classes, D_euc, "precomputed", D_cos,
                    )
                )

                cos_pred = AgglomerativeClustering(
                    n_clusters=k, metric="precomputed", linkage=linkage
                ).fit_predict(D_cos)
                rows.append(
                    _ami_metrics_row(
                        model_family, variant, seed, f"agg_{linkage}", "cosine", k,
                        y_true, cos_pred, n_true_classes, D_cos, "precomputed", D_cos,
                    )
                )

            # 4. Spectral: nearest_neighbors (10, 15, 20) & precomputed shifted cosine
            for nn_k in (10, 15, 20):
                if nn_k >= N:
                    continue
                try:
                    sp_nn = SpectralClustering(
                        n_clusters=k,
                        affinity="nearest_neighbors",
                        n_neighbors=nn_k,
                        assign_labels="kmeans",
                        random_state=42,
                    ).fit_predict(X_l2_iso)
                except Exception:
                    sp_nn = np.zeros(N, dtype=np.int64)
                rows.append(
                    _ami_metrics_row(
                        model_family, variant, seed, f"spectral_nn{nn_k}", "cosine_l2", k,
                        y_true, sp_nn, n_true_classes, D_cos, "precomputed", D_cos,
                    )
                )

            try:
                sp_cos = SpectralClustering(
                    n_clusters=k,
                    affinity="precomputed",
                    assign_labels="kmeans",
                    random_state=42,
                ).fit_predict(S_cos)
            except Exception:
                sp_cos = np.zeros(N, dtype=np.int64)
            rows.append(
                _ami_metrics_row(
                    model_family, variant, seed, "spectral_cosine", "cosine", k,
                    y_true, sp_cos, n_true_classes, D_cos, "precomputed", D_cos,
                )
            )

        # 5. DBSCAN (Euclidean standardized & Cosine)
        db_euc = _tune_and_run_dbscan(D_euc_std, min_samples=5)
        rows.append(
            _ami_metrics_row(
                model_family, variant, seed, "dbscan", "euclidean_std", -1,
                y_true, db_euc, n_true_classes, D_euc_std, "precomputed", D_cos,
            )
        )
        db_cos = _tune_and_run_dbscan(D_cos, min_samples=5)
        rows.append(
            _ami_metrics_row(
                model_family, variant, seed, "dbscan", "cosine", -1,
                y_true, db_cos, n_true_classes, D_cos, "precomputed", D_cos,
            )
        )

    return rows


def _ami_worker_init() -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def _ami_worker_task(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
    k_values: tuple[int, ...],
    checkpoint_path: str,
) -> list[dict]:
    cp = Path(checkpoint_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            return pickle.load(fh)

    data = np.load(emb_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)
    fids = [str(x) for x in data["food_ids"].tolist()]
    assert fids == expected_food_ids, f"food_id mismatch in {emb_path}"

    rows = evaluate_clustering_with_ami(
        X=X,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        k_values=k_values,
    )
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    tmp.replace(cp)
    return rows


def run_all_ami_clustering(
    embedding_paths: dict[tuple[str, str, int], Path],
    dataset: FoodDataset,
    k_values: tuple[int, ...] = (10, 15, 20, 25, 30, 35),
    n_workers: int = 10,
    checkpoint_dir: Path = PHASE3_AMI_PARTS_DIR,
    out_all_csv: Path = PHASE3_DIR / "clustering_with_ami_all.csv",
    out_single_k30_csv: Path = PHASE3_DIR / "clustering_single_partition_k30.csv",
    out_ami_vs_nmi_csv: Path = PHASE3_DIR / "clustering_ami_vs_nmi_by_k.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Re-compute clustering with AMI across all cached Phase 2 + 2.5 + 3 embeddings."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    items = sorted(embedding_paths.items(), key=lambda kv: kv[0])
    all_rows: list[dict] = []

    if n_workers <= 1 or len(items) <= 1:
        for (fam, var, seed), p in items:
            cp = checkpoint_dir / f"{fam}__{var}__seed{seed}.pkl"
            rows = _ami_worker_task(
                fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, k_values, str(cp)
            )
            all_rows.extend(rows)
    else:
        max_w = min(n_workers, len(items))
        logger.info("Running AMI clustering across %d representations using %d workers...", len(items), max_w)
        with ProcessPoolExecutor(max_workers=max_w, initializer=_ami_worker_init) as ex:
            fut_map = {}
            for (fam, var, seed), p in items:
                cp = checkpoint_dir / f"{fam}__{var}__seed{seed}.pkl"
                fut = ex.submit(
                    _ami_worker_task,
                    fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, k_values, str(cp),
                )
                fut_map[fut] = (fam, var, seed)
            done = 0
            for fut in as_completed(fut_map):
                rows = fut.result()
                all_rows.extend(rows)
                done += 1
                if done % 25 == 0 or done == len(items):
                    logger.info("AMI clustering progress: %d / %d", done, len(items))

    df_all = pd.DataFrame(all_rows, columns=AMI_CLUSTERING_COLUMNS).sort_values(
        ["model_family", "variant", "seed", "k_requested", "algorithm", "metric_space"]
    ).reset_index(drop=True)
    out_all_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_all_csv, index=False)

    df_single = build_single_partition_k30_summary(df_all, out_single_k30_csv)
    df_by_k = build_ami_vs_nmi_by_k_summary(df_all, out_ami_vs_nmi_csv)
    return df_all, df_single, df_by_k


def build_single_partition_k30_summary(
    df_ami: pd.DataFrame,
    out_csv: Path = PHASE3_DIR / "clustering_single_partition_k30.csv",
) -> pd.DataFrame:
    """Build strict same-partition k=30 clustering summary under two zero-leakage protocols:
      1. `fixed_spectral_cosine`: spectral_cosine (metric_space='cosine') at k=30 for every model.
      2. `unsupervised_best_silhouette`: for each model at k=30, pick the single (algorithm, metric_space)
         maximizing mean internal cosine_silhouette (excluding dbscan & legacy RBF) without label access.
    """
    k30 = df_ami[df_ami["k_requested"] == 30].copy()
    k30 = k30[~k30["algorithm"].isin(["dbscan", "spectral_legacy_rbf_gamma1"])]

    grouped = (
        k30.groupby(["model_family", "variant", "algorithm", "metric_space"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            k_actual_mean=("k_actual", "mean"),
            ari=("ari", "mean"),
            ari_std=("ari", "std"),
            ami=("ami", "mean"),
            ami_std=("ami", "std"),
            nmi=("nmi", "mean"),
            nmi_std=("nmi", "std"),
            mapped_macro_f1=("mapped_macro_f1", "mean"),
            mapped_macro_f1_std=("mapped_macro_f1", "std"),
            mapped_precision=("mapped_precision", "mean"),
            mapped_recall=("mapped_recall", "mean"),
            silhouette=("silhouette", "mean"),
            cosine_silhouette=("cosine_silhouette", "mean"),
        )
    )

    out_rows: list[dict] = []

    # Protocol 1: fixed_spectral_cosine
    p1 = grouped[(grouped["algorithm"] == "spectral_cosine") & (grouped["metric_space"] == "cosine")].copy()
    p1.insert(0, "protocol", "fixed_spectral_cosine")
    out_rows.extend(p1.to_dict(orient="records"))

    # Protocol 2: unsupervised_best_silhouette (single winning (algorithm, metric_space) per model)
    for (fam, var), grp in grouped.groupby(["model_family", "variant"], sort=True):
        valid = grp[grp["cosine_silhouette"].notna() & (grp["k_actual_mean"] >= 2.0)]
        if not valid.empty:
            winner = valid.sort_values(
                ["cosine_silhouette", "algorithm", "metric_space"], ascending=[False, True, True]
            ).iloc[0]
        else:
            # Fallback for degenerate 1D cosine (e.g., AnnotationDensity_1D): pick best native silhouette
            valid_nat = grp[grp["silhouette"].notna() & (grp["k_actual_mean"] >= 2.0)]
            winner = (
                valid_nat.sort_values(["silhouette", "algorithm", "metric_space"], ascending=[False, True, True]).iloc[0]
                if not valid_nat.empty
                else grp.iloc[0]
            )
        rec = winner.to_dict()
        rec = {"protocol": "unsupervised_best_silhouette", **rec}
        out_rows.append(rec)

    df_out = pd.DataFrame(out_rows).sort_values(
        ["protocol", "ami", "mapped_macro_f1"], ascending=[True, False, False]
    ).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    logger.info("Saved single-partition k=30 clustering summary (%d rows) to %s", len(df_out), out_csv)
    return df_out


def build_ami_vs_nmi_by_k_summary(
    df_ami: pd.DataFrame,
    out_csv: Path = PHASE3_DIR / "clustering_ami_vs_nmi_by_k.csv",
    model_keys: tuple[str, ...] = TOP_MODELS_BY_K,
) -> pd.DataFrame:
    """Summarize (ari, ami, nmi, mapped_macro_f1, silhouette) across k in {10..35} under spectral_cosine."""
    sub = df_ami[
        (df_ami["algorithm"] == "spectral_cosine")
        & (df_ami["metric_space"] == "cosine")
        & (df_ami["k_requested"] > 0)
    ].copy()
    sub["model_key"] = sub["model_family"].astype(str) + "::" + sub["variant"].astype(str)
    if model_keys:
        filtered = sub[sub["model_key"].isin(set(model_keys))]
        if not filtered.empty:
            sub = filtered

    summary = (
        sub.groupby(["model_family", "variant", "model_key", "k_requested"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            k_actual_mean=("k_actual", "mean"),
            ari=("ari", "mean"),
            ami=("ami", "mean"),
            nmi=("nmi", "mean"),
            mapped_macro_f1=("mapped_macro_f1", "mean"),
            silhouette=("silhouette", "mean"),
        )
        .sort_values(["model_key", "k_requested"])
        .reset_index(drop=True)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)
    logger.info("Saved AMI vs NMI by k summary (%d rows) to %s", len(summary), out_csv)
    return summary
