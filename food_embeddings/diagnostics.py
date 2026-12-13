"""Final Revision Block 2: Primary Ungated Biomarkers (Table 7), Cluster-Size Audit,
Planned 14-Contrast Nadeau-Bengio/Bayesian Table, Bootstrap 95% CIs, & Updated AMI-by-k.

Strictly isolated under `results/final_revision/`. Reads Phase 2 / 2.5 / 3 caches read-only.
"""

from __future__ import annotations

import logging
import os
import warnings
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import SpectralClustering
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import evaluate_probes, hungarian_macro_metrics
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_DIR,
    FINAL_REV_EMBEDDINGS_DIR,
    load_final_rev_embedding,
)
from food_embeddings.idf_and_transformer import (
    PHASE2_REPRESENTATIVE_FOODS,
    train_mvc_tasteformer_v2,
)
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_EMBEDDINGS_DIR,
    PHASE3_DIR,
    PHASE3_EMBEDDINGS_DIR,
    load_phase3_embedding,
)
from food_embeddings.bayesian_stats_and_ami import nadeau_bengio_and_bayesian_test
from food_embeddings.utils import DEFAULT_SEEDS, TASTE_NAMES, l2_normalize

logger = logging.getLogger(__name__)

# Exact 12 models for Cluster-Size Audit (Section 4.2)
AUDIT_12_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("Baseline", "BinaryPresence", (42,)),
    ("Baseline", "TFIDF_SVD_d100", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d75", (42,)),
    ("Baseline", "Random4V_TFIDF_SVD_d75", DEFAULT_SEEDS),
    ("CBOW", "fixed_order_d100_w10_taste_weighted", DEFAULT_SEEDS),
    ("MorganECFP4", "Morgan_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "ChemBERTa_IDFTastePool_PCA200", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "MoLFormer_RandomSimplex4View_PCA100", DEFAULT_SEEDS),
    ("Transformer", "MVC_TasteFormer_v2_NoGate_d256", DEFAULT_SEEDS),
    ("Fusion", "TFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
    ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
)

# 14 models for Bootstrap 95% CIs (Section 4.4 = 12 above + MVC_LOO_d512 + TasteWeighted_TFIDF_SVD_d100)
BOOTSTRAP_14_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = AUDIT_12_MODELS + (
    ("Transformer", "MVC_LOO_d512", DEFAULT_SEEDS),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d100", (42,)),
)

# Exact 14 planned scientific contrasts (Section 4.3)
PLANNED_14_CONTRASTS: tuple[tuple[int, str, str], ...] = (
    (1, "Baseline::TFIDF_SVD_d100", "MolEncoder::MoLFormer_IDFTastePool"),
    (2, "Baseline::TFIDF_SVD_d100", "Transformer::MVC_TasteFormer_v2_NoGate_d256"),
    (3, "Baseline::TFIDF_SVD_d100", "MorganECFP4::Morgan_IDFTastePool"),
    (4, "Baseline::TFIDF_SVD_d100", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
    (5, "Baseline::TFIDF_SVD_d100", "Fusion::TFIDF100_MoLFormerIDFTastePCA100_JointPCA100"),
    (6, "Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::Random4V_TFIDF_SVD_d75"),
    (7, "MolEncoder::MoLFormer_IDFTastePool", "MorganECFP4::Morgan_IDFTastePool"),
    (8, "MolEncoder::MoLFormer_IDFTastePool", "MolEncoder::MoLFormer_IDFRandomSimplex4View"),
    (9, "MolEncoder::MoLFormer_IDFTastePool_PCA100", "MolEncoder::MoLFormer_RandomSimplex4View_PCA100"),
    (10, "MolEncoder::MoLFormer_IDFTastePool", "MolEncoder::MoLFormer_MeanPool"),
    (11, "Transformer::MVC_TasteFormer_v2_NoGate_d256", "Transformer::MVC_LOO_RawP"),
    (12, "Transformer::MVC_TasteFormer_v2_NoGate_d256", "Transformer::SetTransformer_SingleView"),
    (13, "Transformer::MVC_TasteFormer_v2_NoGate_d256", "Transformer::MVC_LOO_DotPMA_TempMatched"),
    (14, "Transformer::MVC_TasteFormer_v2_NoGate_d256", "Transformer::MVC_TasteFormer_v2_d256"),
)

# Paired bootstrap headline comparisons (Section 4.4)
PAIRED_BOOTSTRAP_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "MolEncoder::MoLFormer_RandomSimplex4View_PCA100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Baseline::TFIDF_SVD_d100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "MorganECFP4::Morgan_IDFTastePool_PCA100"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::Random4V_TFIDF_SVD_d75"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::TFIDF_SVD_d100"),
)


def load_embedding_any_phase(stem: str) -> tuple[np.ndarray, list[str]]:
    """Search Final Revision, Phase 3, Phase 2.5, and Phase 2 caches read-only."""
    for d in (FINAL_REV_EMBEDDINGS_DIR, PHASE3_EMBEDDINGS_DIR, PHASE2_5_EMBEDDINGS_DIR, PHASE2_EMBEDDINGS_DIR):
        p = d / f"{stem}.npz"
        if p.exists():
            return load_phase3_embedding(stem, cache_dir=d)
    raise FileNotFoundError(f"Embedding cache not found for {stem}")


# ---------------------------------------------------------------------------
# Section 4.1: Primary Ungated Biomarker Table (MVC_TasteFormer_v2_NoGate_d256, seed=42)
# ---------------------------------------------------------------------------


def export_primary_nogate_biomarkers(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    epochs: int = 100,
    batch_size: int = 64,
    seed: int = 42,
    top_n: int = 5,
    out_csv: Path = FINAL_REV_DIR / "top_attended_compounds_primary_nogate.csv",
    summary_csv: Path = FINAL_REV_DIR / "primary_nogate_attention_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically reproduce primary ungated MVC_TasteFormer_v2_NoGate_d256 (seed=42),
    verify agreement with cached Phase 2.5 embedding, and export Table 7 biomarkers.
    """
    logger.info("Reproducing primary ungated MVC_TasteFormer_v2_NoGate_d256 (seed=%d) for Table 7...", seed)
    res = train_mvc_tasteformer_v2(
        dataset=dataset,
        mol_embeddings=molformer_emb,
        idf=idf,
        idf_z=idf_z,
        K=64,
        d_h=64,
        use_gate=False,
        p_drop=0.20,
        tau=0.1,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
    )

    # Verify agreement against cached Phase 2.5 MVC_TasteFormer_v2_NoGate_d256 seed=42
    cached_path = PHASE2_5_EMBEDDINGS_DIR / f"Transformer__MVC_TasteFormer_v2_NoGate_d256__seed{seed}.npz"
    max_emb_diff = float("nan")
    logreg_repro = float("nan")
    logreg_cached = float("nan")
    if cached_path.exists():
        emb_cached, fids = load_phase3_embedding(
            f"Transformer__MVC_TasteFormer_v2_NoGate_d256__seed{seed}", cache_dir=PHASE2_5_EMBEDDINGS_DIR
        )
        assert fids == dataset.food_ids
        max_emb_diff = float(np.max(np.abs(res.embeddings - emb_cached)))
        p_repro = pd.DataFrame(
            evaluate_probes(res.embeddings, dataset.y_true, "Transformer", "repro", seed, dataset.n_classes, 3, 10, 42)
        )
        p_cache = pd.DataFrame(
            evaluate_probes(emb_cached, dataset.y_true, "Transformer", "cached", seed, dataset.n_classes, 3, 10, 42)
        )
        logreg_repro = float(p_repro[p_repro["probe_type"] == "logreg"]["macro_f1"].mean())
        logreg_cached = float(p_cache[p_cache["probe_type"] == "logreg"]["macro_f1"].mean())
        logger.info(
            "Primary ungated seed=%d verification: max|diff|=%.6e, LogReg F1 repro=%.5f vs cached=%.5f (|delta|=%.6f)",
            seed, max_emb_diff, logreg_repro, logreg_cached, abs(logreg_repro - logreg_cached),
        )

    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    selected_indices = [fid_to_idx[f] for f in PHASE2_REPRESENTATIVE_FOODS if f in fid_to_idx]

    rows: list[dict] = []
    top1_weights: list[float] = []
    entropies: list[float] = []

    for f_idx in selected_indices:
        fid = dataset.food_ids[f_idx]
        cat = dataset.categories[f_idx]
        for t, t_name in enumerate(TASTE_NAMES):
            attn = res.attention_weights[f_idx, t]
            pad = res.view_pad_masks[f_idx, t]
            c_idx = res.view_indices[f_idx, t]
            valid_pos = np.flatnonzero(~pad)
            n_valid = len(valid_pos)
            if n_valid == 0:
                continue

            valid_attn = attn[valid_pos].astype(np.float64)
            top1_weights.append(float(valid_attn.max()))
            if n_valid > 1:
                h = float(-np.sum(valid_attn * np.log(np.clip(valid_attn, 1e-12, 1.0))))
                norm_h = float(h / np.log(float(n_valid)))
            else:
                norm_h = 0.0
            entropies.append(norm_h)

            top_pos = valid_pos[np.argsort(-attn[valid_pos])[:top_n]]
            for rank_i, pos in enumerate(top_pos, start=1):
                cid_i = int(c_idx[pos])
                p = dataset.taste_probs[cid_i]
                idf_val = float(idf[cid_i])
                rows.append(
                    {
                        "food_id": fid,
                        "category": cat,
                        "taste_view": t_name,
                        "rank_in_view": int(rank_i),
                        "compound_id": dataset.compound_ids[cid_i],
                        "compound_name": dataset.compound_names[cid_i],
                        "parent_smiles": dataset.parent_smiles[cid_i],
                        "p_bitter": float(p[0]),
                        "p_sweet": float(p[1]),
                        "p_umami": float(p[2]),
                        "p_other": float(p[3]),
                        "idf": idf_val,
                        "idf_x_taste_score": float(idf_val * float(p[t])),
                        "attention_weight": float(attn[pos]),
                        "normalized_entropy": norm_h,
                    }
                )

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    df_sum = pd.DataFrame(
        [
            {
                "variant": "MVC_TasteFormer_v2_NoGate_d256",
                "seed": int(seed),
                "n_rep_foods": len(selected_indices),
                "n_food_view_pairs": len(top1_weights),
                "s_bitter": float(res.learned_scales[0]),
                "s_sweet": float(res.learned_scales[1]),
                "s_umami": float(res.learned_scales[2]),
                "s_other": float(res.learned_scales[3]),
                "top1_attn_mean": float(np.mean(top1_weights)),
                "top1_attn_median": float(np.median(top1_weights)),
                "top1_attn_max": float(np.max(top1_weights)),
                "norm_entropy_mean": float(np.mean(entropies)),
                "norm_entropy_median": float(np.median(entropies)),
                "max_emb_diff_vs_cached": max_emb_diff,
                "logreg_f1_repro": logreg_repro,
                "logreg_f1_cached": logreg_cached,
                "logreg_f1_abs_diff": abs(logreg_repro - logreg_cached) if np.isfinite(logreg_repro) else float("nan"),
            }
        ]
    )
    df_sum.to_csv(summary_csv, index=False)
    logger.info(
        "Exported %d primary ungated biomarker rows to %s (top1_mean=%.4f, Hn_mean=%.4f)",
        len(df), out_csv, float(np.mean(top1_weights)), float(np.mean(entropies)),
    )
    return df, df_sum


# ---------------------------------------------------------------------------
# Section 4.2: Cluster-Size Distribution Audit at k = 30 (Spectral Cosine)
# ---------------------------------------------------------------------------


def _spectral_cosine_partition(X: np.ndarray, k: int = 30) -> np.ndarray:
    X_l2 = l2_normalize(np.asarray(X, dtype=np.float32)).astype(np.float64)
    S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0)
    np.fill_diagonal(S_cos, 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SpectralClustering(
            n_clusters=k, affinity="precomputed", assign_labels="kmeans", random_state=42
        ).fit_predict(S_cos).astype(np.int64)


def _partition_size_and_purity_stats(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict:
    N = len(y_true)
    uniq, inv, counts = np.unique(y_pred, return_inverse=True, return_counts=True)
    n_clusters = len(uniq)

    probs = counts.astype(np.float64) / float(N)
    h_c = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))

    contingency = np.zeros((n_clusters, n_classes), dtype=np.int64)
    np.add.at(contingency, (inv, y_true), 1)
    weighted_purity = float(contingency.max(axis=1).sum()) / float(N)

    row_ind, col_ind = linear_sum_assignment(-contingency)
    n_matched_pos = int(sum(1 for r, c in zip(row_ind, col_ind) if contingency[r, c] > 0))

    ari = float(adjusted_rand_score(y_true, y_pred))
    ami = float(adjusted_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
    mf1, _, _ = hungarian_macro_metrics(y_true, y_pred, n_true_classes=n_classes)

    return {
        "ari": ari,
        "ami": ami,
        "nmi": nmi,
        "mapped_macro_f1": mf1,
        "min_size": float(counts.min()),
        "q25_size": float(np.percentile(counts, 25)),
        "median_size": float(np.median(counts)),
        "q75_size": float(np.percentile(counts, 75)),
        "max_size": float(counts.max()),
        "size_std": float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0,
        "cluster_entropy_H_C": h_c,
        "n_clusters_le3": float((counts <= 3).sum()),
        "n_clusters_ge50": float((counts >= 50).sum()),
        "n_matched_classes_f1_gt_0": float(n_matched_pos),
        "weighted_purity": weighted_purity,
    }


def run_cluster_size_audit_k30(
    dataset: FoodDataset,
    model_specs: tuple[tuple[str, str, tuple[int, ...]], ...] = AUDIT_12_MODELS,
    out_csv: Path = FINAL_REV_DIR / "cluster_size_audit_k30.csv",
) -> pd.DataFrame:
    """Audit cluster-size distributions, entropy, and purity at k=30 under spectral_cosine."""
    rows: list[dict] = []
    for fam, var, seeds in model_specs:
        seed_stats = []
        for s in seeds:
            emb, fids = load_embedding_any_phase(f"{fam}__{var}__seed{s}")
            assert fids == dataset.food_ids
            y_pred = _spectral_cosine_partition(emb, k=30)
            seed_stats.append(_partition_size_and_purity_stats(dataset.y_true, y_pred, dataset.n_classes))
        df_s = pd.DataFrame(seed_stats)
        row = {"model_key": f"{fam}::{var}", "n_seeds": len(seeds)}
        for col in df_s.columns:
            row[col] = float(df_s[col].mean())
        rows.append(row)

    df = pd.DataFrame(rows).sort_values("ami", ascending=False).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved k=30 cluster-size audit (%d models) to %s", len(df), out_csv)
    return df


# ---------------------------------------------------------------------------
# Section 4.3: Planned 14-Contrast Nadeau-Bengio & Bayesian Correlated t-Test
# ---------------------------------------------------------------------------


def holm_bonferroni_ordered(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Exact Holm-Bonferroni step-down adjusted p-values for an ordered sequence of m tests.

    Guaranteed monotonic with respect to sorted raw p-values and bounded in [0, 1].
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    order = np.argsort(p, kind="mergesort")
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for i in range(m):
        val = (m - i) * sorted_p[i]
        running_max = max(running_max, val)
        adj_sorted[i] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def run_planned_14_contrasts(
    probes_all_df: pd.DataFrame,
    contrasts: tuple[tuple[int, str, str], ...] = PLANNED_14_CONTRASTS,
    out_csv: Path = FINAL_REV_DIR / "planned_contrasts_stats.csv",
) -> pd.DataFrame:
    """Compute Nadeau-Bengio + Bayesian correlated t-test with 14-contrast family Holm correction."""
    df = probes_all_df.copy()
    df["model_key"] = df["model_family"].astype(str) + "::" + df["variant"].astype(str)

    all_rows: list[dict] = []
    for probe_type in ("logreg", "knn_cosine_k5"):
        sub = df[df["probe_type"] == probe_type]
        piv = (
            sub.groupby(["fold_id", "model_key"])["macro_f1"]
            .mean()
            .unstack("model_key")
            .dropna(axis=1, how="any")
        )

        metric_rows: list[dict] = []
        raw_p_list: list[float] = []
        for cid, model_a, model_b in contrasts:
            if model_a not in piv.columns or model_b not in piv.columns:
                raise KeyError(f"Missing model in probes for contrast #{cid}: {model_a} vs {model_b}")
            res = nadeau_bengio_and_bayesian_test(
                piv[model_a].to_numpy(dtype=np.float64),
                piv[model_b].to_numpy(dtype=np.float64),
                test_train_ratio=0.5,
                ropes=(0.01, 0.005),
            )
            r01 = res["bayesian"]["rope_0.010"]
            r005 = res["bayesian"]["rope_0.005"]
            raw_p_list.append(res["p_nb"])
            metric_rows.append(
                {
                    "probe_type": probe_type,
                    "metric": "macro_f1",
                    "contrast_id": int(cid),
                    "model_A": model_a,
                    "model_B": model_b,
                    "mean_A": res["mean_a"],
                    "mean_B": res["mean_b"],
                    "diff_A_minus_B": res["mean_diff_a_minus_b"],
                    "se_nb": res["se_nb"],
                    "t_nb": res["t_nb"],
                    "df": res["df"],
                    "p_nb_raw": res["p_nb"],
                    "p_A_gt_B_rope01": r01["p_a_gt_b"],
                    "p_ROPE_rope01": r01["p_rope"],
                    "p_B_gt_A_rope01": r01["p_b_gt_a"],
                    "p_A_gt_B_rope005": r005["p_a_gt_b"],
                    "p_ROPE_rope005": r005["p_rope"],
                    "p_B_gt_A_rope005": r005["p_b_gt_a"],
                }
            )

        adj_p = holm_bonferroni_ordered(raw_p_list)
        for row, ph in zip(metric_rows, adj_p):
            row["p_nb_holm14"] = float(ph)
            row["sig_raw_0_05"] = bool(row["p_nb_raw"] < 0.05)
            row["sig_holm14_0_05"] = bool(ph < 0.05)
        all_rows.extend(metric_rows)

    df_out = pd.DataFrame(all_rows).sort_values(["probe_type", "contrast_id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    logger.info("Saved planned 14-contrast table (%d rows) to %s", len(df_out), out_csv)
    return df_out


# ---------------------------------------------------------------------------
# Section 4.4: Bootstrap 95% CIs (LOO MAP & Spectral Cosine k=30) + AMI-by-k Update
# ---------------------------------------------------------------------------


def _per_food_ap_vector(X: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """Exact per-food LOO Cosine Average Precision vector of shape (N,)."""
    X_l2 = l2_normalize(np.asarray(X, dtype=np.float32)).astype(np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = len(y_true)
    S = X_l2 @ X_l2.T
    np.fill_diagonal(S, -np.inf)

    ap = np.zeros(N, dtype=np.float64)
    for i in range(N):
        order = np.argsort(-S[i])[:-1]
        rel = (y_true[order] == y_true[i]).astype(np.float64)
        n_rel = int(rel.sum())
        if n_rel == 0:
            continue
        rel_pos = np.flatnonzero(rel > 0.5)
        cum_rel = np.arange(1, len(rel_pos) + 1, dtype=np.float64)
        ap[i] = (cum_rel / (rel_pos.astype(np.float64) + 1.0)).mean()
    return ap


def run_bootstrap_cis_and_paired_diffs(
    dataset: FoodDataset,
    model_specs: tuple[tuple[str, str, tuple[int, ...]], ...] = BOOTSTRAP_14_MODELS,
    paired_specs: tuple[tuple[str, str], ...] = PAIRED_BOOTSTRAP_COMPARISONS,
    n_boot: int = 1000,
    seed: int = 42,
    out_ci_csv: Path = FINAL_REV_DIR / "bootstrap_ci_clustering_retrieval.csv",
    out_paired_csv: Path = FINAL_REV_DIR / "bootstrap_paired_diffs.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run B=1000 food-level bootstrap 95% CIs on LOO MAP and Spectral Cosine k=30 (AMI/ARI/Map-F1)."""
    y_true = dataset.y_true
    N = dataset.n_foods
    n_classes = dataset.n_classes

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, N, size=(n_boot, N))

    ci_rows: list[dict] = []
    boot_stores: dict[str, dict[str, np.ndarray | float]] = {}

    for fam, var, seeds in model_specs:
        key = f"{fam}::{var}"
        ap_per_seed: list[np.ndarray] = []
        preds_per_seed: list[np.ndarray] = []
        point_ami_seeds: list[float] = []
        point_ari_seeds: list[float] = []
        point_mf1_seeds: list[float] = []

        for s in seeds:
            emb, fids = load_embedding_any_phase(f"{fam}__{var}__seed{s}")
            assert fids == dataset.food_ids
            ap_s = _per_food_ap_vector(emb, y_true)
            yp_s = _spectral_cosine_partition(emb, k=30)
            ap_per_seed.append(ap_s)
            preds_per_seed.append(yp_s)
            point_ami_seeds.append(float(adjusted_mutual_info_score(y_true, yp_s, average_method="arithmetic")))
            point_ari_seeds.append(float(adjusted_rand_score(y_true, yp_s)))
            mf1_s, _, _ = hungarian_macro_metrics(y_true, yp_s, n_true_classes=n_classes)
            point_mf1_seeds.append(float(mf1_s))

        # Per-food AP averaged across seeds -> exact point MAP & fast vectorized bootstrap
        ap_mean_food = np.mean(ap_per_seed, axis=0)  # (N,)
        map_point = float(ap_mean_food.mean())
        map_seed_std = float(np.std([float(a.mean()) for a in ap_per_seed], ddof=1)) if len(seeds) > 1 else float("nan")
        boot_map = ap_mean_food[boot_idx].mean(axis=1)  # (B,)

        # Fixed-partition clustering bootstrap across B resamples (averaged across seeds per resample b)
        boot_ami = np.zeros(n_boot, dtype=np.float64)
        boot_ari = np.zeros(n_boot, dtype=np.float64)
        boot_mf1 = np.zeros(n_boot, dtype=np.float64)
        for yp_s in preds_per_seed:
            for b in range(n_boot):
                idx = boot_idx[b]
                yt_b = y_true[idx]
                yp_b = yp_s[idx]
                boot_ami[b] += adjusted_mutual_info_score(yt_b, yp_b, average_method="arithmetic")
                boot_ari[b] += adjusted_rand_score(yt_b, yp_b)
                boot_mf1[b] += hungarian_macro_metrics(yt_b, yp_b, n_true_classes=n_classes)[0]
        boot_ami /= float(len(preds_per_seed))
        boot_ari /= float(len(preds_per_seed))
        boot_mf1 /= float(len(preds_per_seed))

        ami_point = float(np.mean(point_ami_seeds))
        ari_point = float(np.mean(point_ari_seeds))
        mf1_point = float(np.mean(point_mf1_seeds))

        boot_stores[key] = {
            "map_point": map_point,
            "ami_point": ami_point,
            "mf1_point": mf1_point,
            "boot_map": boot_map,
            "boot_ami": boot_ami,
            "boot_mf1": boot_mf1,
        }

        ci_rows.append(
            {
                "model_key": key,
                "n_seeds": len(seeds),
                "n_boot": int(n_boot),
                "map_point": map_point,
                "map_boot_mean": float(boot_map.mean()),
                "map_ci_lo": float(np.percentile(boot_map, 2.5)),
                "map_ci_hi": float(np.percentile(boot_map, 97.5)),
                "map_boot_se": float(boot_map.std(ddof=1)),
                "map_seed_std": map_seed_std,
                "ami_point": ami_point,
                "ami_boot_mean": float(boot_ami.mean()),
                "ami_ci_lo": float(np.percentile(boot_ami, 2.5)),
                "ami_ci_hi": float(np.percentile(boot_ami, 97.5)),
                "ami_boot_se": float(boot_ami.std(ddof=1)),
                "ami_seed_std": float(np.std(point_ami_seeds, ddof=1)) if len(seeds) > 1 else float("nan"),
                "ari_point": ari_point,
                "ari_boot_mean": float(boot_ari.mean()),
                "ari_ci_lo": float(np.percentile(boot_ari, 2.5)),
                "ari_ci_hi": float(np.percentile(boot_ari, 97.5)),
                "ari_boot_se": float(boot_ari.std(ddof=1)),
                "ari_seed_std": float(np.std(point_ari_seeds, ddof=1)) if len(seeds) > 1 else float("nan"),
                "mapped_macro_f1_point": mf1_point,
                "mapped_macro_f1_boot_mean": float(boot_mf1.mean()),
                "mapped_macro_f1_ci_lo": float(np.percentile(boot_mf1, 2.5)),
                "mapped_macro_f1_ci_hi": float(np.percentile(boot_mf1, 97.5)),
                "mapped_macro_f1_boot_se": float(boot_mf1.std(ddof=1)),
                "mapped_macro_f1_seed_std": float(np.std(point_mf1_seeds, ddof=1)) if len(seeds) > 1 else float("nan"),
            }
        )
        logger.info(
            "Bootstrap CI [%s]: MAP=%.4f [%.4f, %.4f] | AMI=%.4f [%.4f, %.4f]",
            key, map_point, np.percentile(boot_map, 2.5), np.percentile(boot_map, 97.5),
            ami_point, np.percentile(boot_ami, 2.5), np.percentile(boot_ami, 97.5),
        )

    df_ci = pd.DataFrame(ci_rows).sort_values("ami_point", ascending=False).reset_index(drop=True)
    out_ci_csv.parent.mkdir(parents=True, exist_ok=True)
    df_ci.to_csv(out_ci_csv, index=False)

    # Paired bootstrap differences on the exact same B resamples
    paired_rows: list[dict] = []
    for model_a, model_b in paired_specs:
        sa = boot_stores[model_a]
        sb = boot_stores[model_b]
        for metric_name, pt_key, bt_key in (
            ("AMI_k30", "ami_point", "boot_ami"),
            ("LOO_MAP", "map_point", "boot_map"),
            ("Mapped_Macro_F1_k30", "mf1_point", "boot_mf1"),
        ):
            diff_pt = float(sa[pt_key]) - float(sb[pt_key])
            diff_boot = np.asarray(sa[bt_key]) - np.asarray(sb[bt_key])
            ci_lo = float(np.percentile(diff_boot, 2.5))
            ci_hi = float(np.percentile(diff_boot, 97.5))
            # Two-sided bootstrap p-value: 2 * min(P(diff <= 0), P(diff >= 0))
            p_le = float((diff_boot <= 0.0).mean())
            p_ge = float((diff_boot >= 0.0).mean())
            p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
            paired_rows.append(
                {
                    "metric": metric_name,
                    "model_A": model_a,
                    "model_B": model_b,
                    "point_A": float(sa[pt_key]),
                    "point_B": float(sb[pt_key]),
                    "diff_point_A_minus_B": diff_pt,
                    "diff_boot_mean": float(diff_boot.mean()),
                    "ci_lo": ci_lo,
                    "ci_hi": ci_hi,
                    "boot_se": float(diff_boot.std(ddof=1)),
                    "p_boot_two_sided": p_two,
                    "excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
                }
            )

    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(out_paired_csv, index=False)
    logger.info("Saved bootstrap CIs (%d models) & paired diffs (%d rows).", len(df_ci), len(df_paired))
    return df_ci, df_paired


def export_updated_ami_by_k(
    clustering_final_rev_csv: Path = FINAL_REV_DIR / "clustering_final_rev.csv",
    phase3_by_k_csv: Path = PHASE3_DIR / "clustering_ami_vs_nmi_by_k.csv",
    phase3_all_ami_csv: Path = PHASE3_DIR / "clustering_with_ami_all.csv",
    out_csv: Path = FINAL_REV_DIR / "clustering_ami_by_k_updated.csv",
) -> pd.DataFrame:
    """Extend Phase 3 AMI-by-k table with TasteWeighted_TFIDF_SVD_d75, Random4V_TFIDF_SVD_d75, Morgan_IDFTastePool_PCA100."""
    df_base = pd.read_csv(phase3_by_k_csv)

    # Extract TasteWeighted_TFIDF_SVD_d75 from Phase 3 full AMI table (read-only)
    df_p3_all = pd.read_csv(phase3_all_ami_csv)
    tw75 = df_p3_all[
        (df_p3_all["model_family"] == "Baseline")
        & (df_p3_all["variant"] == "TasteWeighted_TFIDF_SVD_d75")
        & (df_p3_all["algorithm"] == "spectral_cosine")
        & (df_p3_all["metric_space"] == "cosine")
        & (df_p3_all["k_requested"] > 0)
    ].copy()

    # Extract Random4V_TFIDF_SVD_d75 & Morgan_IDFTastePool_PCA100 from Final Revision clustering table
    df_fr = pd.read_csv(clustering_final_rev_csv)
    fr_add = df_fr[
        df_fr["variant"].isin(["Random4V_TFIDF_SVD_d75", "Morgan_IDFTastePool_PCA100", "PhysChem4V_TFIDF_SVD_d75"])
        & (df_fr["algorithm"] == "spectral_cosine")
    ].copy()

    extra = pd.concat([tw75, fr_add], ignore_index=True)
    extra["model_key"] = extra["model_family"].astype(str) + "::" + extra["variant"].astype(str)
    extra_sum = (
        extra.groupby(["model_family", "variant", "model_key", "k_requested"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            k_actual_mean=("k_actual", "mean"),
            ari=("ari", "mean"),
            ami=("ami", "mean"),
            nmi=("nmi", "mean"),
            mapped_macro_f1=("mapped_macro_f1", "mean"),
            silhouette=("silhouette", "mean"),
        )
    )

    df_out = (
        pd.concat([df_base, extra_sum], ignore_index=True)
        .drop_duplicates(subset=["model_key", "k_requested"], keep="last")
        .sort_values(["model_key", "k_requested"])
        .reset_index(drop=True)
    )
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    logger.info("Saved updated AMI-by-k table (%d rows) to %s", len(df_out), out_csv)
    return df_out
