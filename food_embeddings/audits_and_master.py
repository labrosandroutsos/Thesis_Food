"""Final Pre-Submission Audit Blocks 2 & 3:
- Missing 50-subsample paired comparisons & 50-subsample Euclidean AnnotationDensity (1D) floor
- Pairwise partition stability across all C(50, 2) = 1,225 subsample pairs
- CBOW 10,000-word Gensim truncation audit & 50D/w=7 + mean-pooling export
- Attention reranking & denominator audit across all 683 foods and 5 seeds
- Headline Fusion Scenario B OOV, Logistic Regression sparse vs mol block weight norms,
  non-isomeric SMILES overlap across OOV splits, and VirtuousMultiTaste train SMILES check
- Unified 146-configuration master table (`master_all_146_configs.csv`)

Strictly isolated under `results/final_audit/` (zero edits to prior phases).
"""

from __future__ import annotations

import logging
import os
import pickle
import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from food_embeddings.data import FoodDataset
from food_embeddings.permutation_test import AUDIT_CACHE_DIR, AUDIT_DIR, ensure_audit_dirs
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_DIR,
    FINAL_REV_EMBEDDINGS_DIR,
    build_sparse_4view_block_matrix,
)
from food_embeddings.diagnostics import (
    PHASE2_REPRESENTATIVE_FOODS,
    _partition_size_and_purity_stats,
    _spectral_cosine_partition,
)
from food_embeddings.confidence_gating import KBS_DIR, KBS_EMBEDDINGS_DIR
from food_embeddings.stability_and_panels import _load_embedding_any_phase_including_kbs
from food_embeddings.nmf_rdkit_graph import OPT_A_DIR, OPT_A_EMBEDDINGS_DIR
from food_embeddings.inductive_and_panels import _mol_4view_pool_f32
from food_embeddings.stability_and_runtime import draw_stratified_subsamples
from food_embeddings.idf_and_transformer import train_mvc_tasteformer_v2
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_EMBEDDINGS_DIR,
    PHASE3_DIR,
    PHASE3_EMBEDDINGS_DIR,
)
from food_embeddings.oov import (
    _restrict_presence_to_mask,
    compute_seen_only_idf,
    evaluate_asymmetric_probes,
    split_vocabulary_disjoint_halves,
)
from food_embeddings.utils import DEFAULT_SEEDS, REPO_ROOT, TASTE_NAMES, get_device, l2_normalize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Section 4.1 & 4.2: Missing 50-Subsample Pairs, Density1D Floor & Pairwise Partition Stability
# ---------------------------------------------------------------------------

MISSING_PAIRED_SPECS: tuple[tuple[str, str], ...] = (
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Baseline::TasteWeighted_TFIDF_SVD_d100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "MolEncoder::MoLFormer_IDFTastePool_PCA100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Fusion::TFIDF100_MoLFormerIDFTastePCA100_JointPCA100"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::PhysChem4V_TFIDF_SVD_d75"),
    ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d75", "Baseline::PhysChem4V_TFIDF_SVD_d75"),
)

FLAGSHIP_6_PARTITION_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
    ("Baseline", "CG_Soft2_Taste_TFIDF_SVD_d75", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d75", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
    ("MorganECFP4", "Morgan_IDFTastePool_PCA100", (42,)),
    ("Transformer", "MVC_TasteFormer_v2_NoGate_d256", DEFAULT_SEEDS),
)


def _subsample_labels_worker(
    fam: str,
    var: str,
    seeds: tuple[int, ...],
    subsamples: list[np.ndarray],
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
) -> tuple[str, dict]:
    """Compute 50-subsample metrics AND store partition label arrays for pairwise stability."""
    key = f"{fam}::{var}"
    B = len(subsamples)
    ami_b = np.zeros(B, dtype=np.float64)
    ari_b = np.zeros(B, dtype=np.float64)
    mf1_b = np.zeros(B, dtype=np.float64)
    labels_by_seed: dict[int, list[np.ndarray]] = {}

    for s in seeds:
        X, fids = _load_embedding_any_phase_including_kbs(f"{fam}__{var}__seed{s}")
        assert fids == expected_food_ids
        lbls_s: list[np.ndarray] = []
        for b, idx in enumerate(subsamples):
            yp = _spectral_cosine_partition(X[idx], k=30)
            st = _partition_size_and_purity_stats(y_true[idx], yp, n_classes)
            ami_b[b] += st["ami"] / len(seeds)
            ari_b[b] += st["ari"] / len(seeds)
            mf1_b[b] += st["mapped_macro_f1"] / len(seeds)
            lbls_s.append(yp.astype(np.int32))
        labels_by_seed[int(s)] = lbls_s

    return key, {"ami": ami_b, "ari": ari_b, "mf1": mf1_b, "labels_by_seed": labels_by_seed}


def run_missing_stability_and_density_floor(
    dataset: FoodDataset,
    n_subsamples: int = 50,
    frac: float = 0.85,
    n_workers: int = 6,
    out_paired_csv: Path = AUDIT_DIR / "missing_stability_paired.csv",
    out_density_csv: Path = AUDIT_DIR / "subsample_density1d_euclidean.csv",
    out_pairwise_csv: Path = AUDIT_DIR / "partition_stability_pairwise.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run Sections 4.1 & 4.2 on the exact same 50 stratified subsamples (seeds 0..49)."""
    ensure_audit_dirs(AUDIT_DIR)
    subsamples = draw_stratified_subsamples(dataset.y_true, n_subsamples=n_subsamples, frac=frac)

    models_needed: list[tuple[str, str, tuple[int, ...]]] = [
        ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
        ("Fusion", "TFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
        ("Baseline", "TasteWeighted_TFIDF_SVD_d100", (42,)),
        ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
        ("Baseline", "TasteWeighted_TFIDF_SVD_d75", (42,)),
        ("Baseline", "CG_Soft2_Taste_TFIDF_SVD_d75", (42,)),
        ("Baseline", "PhysChem4V_TFIDF_SVD_d75", (42,)),
        ("MorganECFP4", "Morgan_IDFTastePool_PCA100", (42,)),
        ("Transformer", "MVC_TasteFormer_v2_NoGate_d256", DEFAULT_SEEDS),
    ]

    cp = AUDIT_CACHE_DIR / "audit_50sub_stores.pkl"
    if cp.exists():
        with open(cp, "rb") as fh:
            stores = pickle.load(fh)
        logger.info("Loaded cached 50-subsample audit stores (%d models)", len(stores))
    else:
        stores = {}
        with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(models_needed))) as ex:
            futs = [
                ex.submit(
                    _subsample_labels_worker, fam, var, seeds, subsamples,
                    dataset.food_ids, dataset.y_true, dataset.n_classes,
                )
                for fam, var, seeds in models_needed
            ]
            for fut in as_completed(futs):
                k, d = fut.result()
                stores[k] = d
                logger.info("50-subsample audit [%s]: AMI=%.4f +- %.4f", k, d["ami"].mean(), d["ami"].std(ddof=1))
        with open(cp, "wb") as fh:
            pickle.dump(stores, fh)

    # 1. Missing 5 paired comparisons (15 rows)
    paired_rows: list[dict] = []
    for m_a, m_b in MISSING_PAIRED_SPECS:
        for metric_label, m_key in (("AMI_k30", "ami"), ("Mapped_Macro_F1_k30", "mf1"), ("ARI_k30", "ari")):
            va = stores[m_a][m_key]
            vb = stores[m_b][m_key]
            diff = va - vb
            p025 = float(np.percentile(diff, 2.5, method="linear"))
            p975 = float(np.percentile(diff, 97.5, method="linear"))
            paired_rows.append(
                {
                    "metric": metric_label,
                    "model_A": m_a,
                    "model_B": m_b,
                    "mean_A": float(va.mean()),
                    "mean_B": float(vb.mean()),
                    "diff_mean_A_minus_B": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "diff_p025": p025,
                    "diff_p975": p975,
                    "prop_A_gt_B": float((diff > 0.0).mean()),
                    "n_A_gt_B": int((diff > 0.0).sum()),
                    "n_subsamples": int(n_subsamples),
                    "interval_excludes_zero": bool((p025 > 0.0) or (p975 < 0.0)),
                }
            )
    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(out_paired_csv, index=False)

    # 2. 50-Subsample Euclidean AnnotationDensity (1D) floor (Agglomerative Average & Ward)
    counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.float64)
    x_1d = np.log1p(counts)[:, None]
    dens_rows: list[dict] = []
    for linkage in ("average", "ward"):
        ami_b = np.zeros(n_subsamples, dtype=np.float64)
        ari_b = np.zeros(n_subsamples, dtype=np.float64)
        mf1_b = np.zeros(n_subsamples, dtype=np.float64)
        for b, idx in enumerate(subsamples):
            x_sub = x_1d[idx]
            if linkage == "ward":
                yp = AgglomerativeClustering(n_clusters=30, linkage="ward").fit_predict(x_sub)
            else:
                D_sub = euclidean_distances(x_sub)
                yp = AgglomerativeClustering(n_clusters=30, metric="precomputed", linkage="average").fit_predict(D_sub)
            st = _partition_size_and_purity_stats(dataset.y_true[idx], yp, dataset.n_classes)
            ami_b[b] = st["ami"]
            ari_b[b] = st["ari"]
            mf1_b[b] = st["mapped_macro_f1"]
        dens_rows.append(
            {
                "model": f"Baseline::AnnotationDensity_1D_Euclidean_{linkage}",
                "linkage": linkage,
                "n_subsamples": int(n_subsamples),
                "n_foods_per_subsample": int(len(subsamples[0])),
                "ami_mean": float(ami_b.mean()),
                "ami_std": float(ami_b.std(ddof=1)),
                "ami_p025": float(np.percentile(ami_b, 2.5, method="linear")),
                "ami_p975": float(np.percentile(ami_b, 97.5, method="linear")),
                "ari_mean": float(ari_b.mean()),
                "ari_std": float(ari_b.std(ddof=1)),
                "mapped_macro_f1_mean": float(mf1_b.mean()),
                "mapped_macro_f1_std": float(mf1_b.std(ddof=1)),
            }
        )
    df_dens = pd.DataFrame(dens_rows)
    df_dens.to_csv(out_density_csv, index=False)

    # 3. Pairwise Partition Stability across all C(50, 2) = 1,225 subsample pairs
    # Precompute index intersections for all 1,225 pairs once
    pair_maps: list[tuple[int, int, np.ndarray, np.ndarray, int]] = []
    pos_lookups = [{int(f): pos for pos, f in enumerate(idx)} for idx in subsamples]
    for a in range(n_subsamples):
        set_a = set(subsamples[a].tolist())
        map_a = pos_lookups[a]
        for b in range(a + 1, n_subsamples):
            shared = sorted(set_a.intersection(subsamples[b].tolist()))
            pa = np.array([map_a[f] for f in shared], dtype=np.int32)
            pb = np.array([pos_lookups[b][f] for f in shared], dtype=np.int32)
            pair_maps.append((a, b, pa, pb, len(shared)))
    shared_lens = np.array([x[4] for x in pair_maps], dtype=np.int32)

    pw_rows: list[dict] = []
    for fam, var, seeds in FLAGSHIP_6_PARTITION_MODELS:
        key = f"{fam}::{var}"
        lbs_dict = stores[key]["labels_by_seed"]
        n_pairs = len(pair_maps)
        ami_pairs = np.zeros(n_pairs, dtype=np.float64)
        ari_pairs = np.zeros(n_pairs, dtype=np.float64)
        for s in seeds:
            lbls = lbs_dict[int(s)]
            for k_i, (a, b, pa, pb, _) in enumerate(pair_maps):
                la = lbls[a][pa]
                lb = lbls[b][pb]
                ami_pairs[k_i] += float(adjusted_mutual_info_score(la, lb)) / len(seeds)
                ari_pairs[k_i] += float(adjusted_rand_score(la, lb)) / len(seeds)
        pw_rows.append(
            {
                "model_key": key,
                "n_seeds": int(len(seeds)),
                "n_subsample_pairs": int(n_pairs),
                "min_shared_foods": int(shared_lens.min()),
                "mean_shared_foods": float(shared_lens.mean()),
                "pairwise_ami_mean": float(ami_pairs.mean()),
                "pairwise_ami_std": float(ami_pairs.std(ddof=1)),
                "pairwise_ami_p025": float(np.percentile(ami_pairs, 2.5, method="linear")),
                "pairwise_ami_p975": float(np.percentile(ami_pairs, 97.5, method="linear")),
                "pairwise_ari_mean": float(ari_pairs.mean()),
                "pairwise_ari_std": float(ari_pairs.std(ddof=1)),
                "pairwise_ari_p025": float(np.percentile(ari_pairs, 2.5, method="linear")),
                "pairwise_ari_p975": float(np.percentile(ari_pairs, 97.5, method="linear")),
            }
        )
    df_pw = pd.DataFrame(pw_rows).sort_values("pairwise_ami_mean", ascending=False).reset_index(drop=True)
    df_pw.to_csv(out_pairwise_csv, index=False)
    logger.info("Saved Block 2 stability audits: paired=%d, density=%d, pairwise=%d", len(df_paired), len(df_dens), len(df_pw))
    return df_paired, df_dens, df_pw


# ---------------------------------------------------------------------------
# Section 5.1: CBOW 10,000-Word Gensim Truncation & 50D/w=7 + Mean-Pooling Audit
# ---------------------------------------------------------------------------


def run_cbow_audit(
    dataset: FoodDataset,
    out_csv: Path = AUDIT_DIR / "cbow_audit.csv",
) -> pd.DataFrame:
    """Audit foods > 10,000 compounds, Gensim MAX_WORDS_IN_BATCH truncation, and export 50D/w=7 & mean rows."""
    ensure_audit_dirs(AUDIT_DIR)
    from gensim.models.word2vec import MAX_WORDS_IN_BATCH

    counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.int64)
    gt_10k_mask = counts > MAX_WORDS_IN_BATCH
    n_gt_10k = int(gt_10k_mask.sum())
    pct_gt_10k = 100.0 * n_gt_10k / float(dataset.n_foods)
    top5_idx = np.argsort(-counts)[:5]
    top5_str = "; ".join(f"{dataset.food_ids[i]} ({int(counts[i])})" for i in top5_idx)

    cbow_src = (REPO_ROOT / "food_embeddings" / "cbow.py").read_text(encoding="utf-8")
    has_chunking = ("chunk" in cbow_src.lower()) or ("MAX_WORDS_IN_BATCH" in cbow_src)
    passes_unchunked = "views[t].append([comp_ids[c] for c in sorted_fc])" in cbow_src
    trunc_status = "chunked" if has_chunking else ("truncated_at_10k_cython" if passes_unchunked else "unknown")

    # Export existing d50_w7 and _mean CBOW summary rows from Phase 3 CSVs (read-only)
    df_p = pd.read_csv(PHASE3_DIR / "probes_summary_all.csv")
    df_r = pd.read_csv(PHASE3_DIR / "retrieval_summary_all.csv")
    df_c = pd.read_csv(PHASE3_DIR / "clustering_single_partition_k30.csv")

    p_cbow = df_p[df_p["model_family"] == "CBOW"].copy()
    mask_target = p_cbow["variant"].str.contains("_d50_w7_") | p_cbow["variant"].str.endswith("_mean")
    p_sub = p_cbow[mask_target]

    lr = p_sub[p_sub["probe_type"] == "logreg"].groupby("variant", as_index=False).agg(
        n_seeds=("seed", "nunique"),
        logreg_macro_f1=("macro_f1", "mean"),
        logreg_weighted_f1=("weighted_f1", "mean"),
        logreg_top3_acc=("top3_acc", "mean"),
    )
    kn = p_sub[p_sub["probe_type"] == "knn_cosine_k5"].groupby("variant", as_index=False).agg(
        knn_cosine_k5_macro_f1=("macro_f1", "mean"),
    )
    ret = df_r[df_r["model_family"] == "CBOW"].groupby("variant", as_index=False).agg(
        loo_p_at_5=("p_at_5", "mean"),
        loo_map=("map", "mean"),
    )
    cl = df_c[
        (df_c["model_family"] == "CBOW")
        & (df_c["algorithm"] == "spectral_cosine")
        & (df_c["metric_space"] == "cosine")
    ][["variant", "ari", "ami", "mapped_macro_f1"]].rename(
        columns={"ari": "spectral_k30_ari", "ami": "spectral_k30_ami", "mapped_macro_f1": "spectral_k30_mapped_macro_f1"}
    )

    df_out = lr.merge(kn, on="variant", how="left").merge(ret, on="variant", how="left").merge(cl, on="variant", how="left")
    df_out["gensim_max_words_in_batch"] = int(MAX_WORDS_IN_BATCH)
    df_out["cbow_code_status"] = trunc_status
    df_out["n_foods_gt_10k"] = n_gt_10k
    df_out["pct_foods_gt_10k"] = pct_gt_10k
    df_out["top5_longest_foods"] = top5_str
    df_out = df_out.sort_values("logreg_macro_f1", ascending=False).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)
    logger.info(
        "CBOW audit: status=%s, MAX_WORDS_IN_BATCH=%d, n_foods>10k=%d (%.2f%%), top5=[%s], exported=%d rows",
        trunc_status, MAX_WORDS_IN_BATCH, n_gt_10k, pct_gt_10k, top5_str, len(df_out),
    )
    return df_out


# ---------------------------------------------------------------------------
# Section 5.2: Attention Reranking & Denominator Audit (All 683 Foods x 5 Seeds)
# ---------------------------------------------------------------------------


def run_attention_reranking_audit(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = 100,
    out_csv: Path = AUDIT_DIR / "attention_reranking_audit.csv",
) -> pd.DataFrame:
    """Audit seed-42 16-food vs all-683-food attention stats & rank-reversal across all 683 foods and 5 seeds."""
    ensure_audit_dirs(AUDIT_DIR)
    dev = get_device(prefer_gpu=True)
    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    rep16_idx = [fid_to_idx[f] for f in PHASE2_REPRESENTATIVE_FOODS if f in fid_to_idx]

    idf_64 = np.asarray(idf, dtype=np.float64)
    tp_64 = dataset.taste_probs.astype(np.float64)
    score_mat = idf_64[:, None] * tp_64  # (V, 4)

    rows: list[dict] = []
    for s in seeds:
        attn_cp = AUDIT_CACHE_DIR / f"mvc_primary_nogate_attn__seed{s}.npz"
        if attn_cp.exists():
            d = np.load(attn_cp, allow_pickle=True)
            attn_all = d["attention_weights"]
            vidx_all = d["view_indices"]
            vpad_all = d["view_pad_masks"]
            max_diff = float(d["max_emb_diff_vs_cached"])
            logger.info("Loaded cached primary NoGate attention seed=%d (max_diff=%.2e)", s, max_diff)
        else:
            logger.info("Reproducing primary ungated MVC_TasteFormer_v2_NoGate_d256 seed=%d on %s for all-683 attention audit...", s, dev)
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
                batch_size=64,
                seed=s,
                device=dev,
            )
            cached_emb, fids = _load_embedding_any_phase_including_kbs(f"Transformer__MVC_TasteFormer_v2_NoGate_d256__seed{s}")
            assert fids == dataset.food_ids
            max_diff = float(np.max(np.abs(res.embeddings - cached_emb)))
            attn_all = res.attention_weights
            vidx_all = res.view_indices
            vpad_all = res.view_pad_masks
            np.savez_compressed(
                attn_cp,
                attention_weights=attn_all,
                view_indices=vidx_all,
                view_pad_masks=vpad_all,
                max_emb_diff_vs_cached=np.asarray(max_diff),
            )
            logger.info("Cached seed=%d attention arrays (max|emb_diff| vs Phase 2.5 = %.3e)", s, max_diff)

        def _summarize_subset(scope_name: str, food_indices: list[int], view_filter: list[int], exclude_singleton: bool) -> dict:
            top1_ws: list[float] = []
            norm_hs: list[float] = []
            pre_ranks: list[int] = []
            rhos: list[float] = []
            n_singletons = 0

            for f_idx in food_indices:
                for t in view_filter:
                    pad = vpad_all[f_idx, t]
                    valid_pos = np.flatnonzero(~pad)
                    n_val = len(valid_pos)
                    if n_val == 0:
                        continue
                    if n_val == 1:
                        n_singletons += 1
                        if exclude_singleton:
                            continue
                    va = attn_all[f_idx, t, valid_pos].astype(np.float64)
                    top1_ws.append(float(va.max()))
                    if n_val > 1:
                        h = float(-np.sum(va * np.log(np.clip(va, 1e-12, 1.0))))
                        norm_hs.append(float(h / np.log(float(n_val))))
                    else:
                        norm_hs.append(0.0)

                    # Note: view_indices are already sorted descending by idf(c) * p_t(c) along axis K!
                    # Verify exact pre-rank (1-indexed) of top-1 attended compound among valid tokens
                    cids = vidx_all[f_idx, t, valid_pos]
                    pre_scores = score_mat[cids, t]
                    best_att_local = int(np.argmax(va))
                    # Pre-rank = 1 + number of valid tokens with strictly higher pre_score (or position in sorted list)
                    pre_rank_1idx = int(best_att_local + 1)
                    pre_ranks.append(pre_rank_1idx)
                    if n_val > 2 and np.std(va) > 1e-12 and np.std(pre_scores) > 1e-12:
                        r_sp, _ = spearmanr(pre_scores, va)
                        if np.isfinite(r_sp):
                            rhos.append(float(r_sp))

            pr_arr = np.asarray(pre_ranks, dtype=np.float64)
            return {
                "seed": int(s),
                "scope": scope_name,
                "exclude_singleton": bool(exclude_singleton),
                "n_pairs": int(len(top1_ws)),
                "n_singleton_pairs_seen": int(n_singletons),
                "max_emb_diff_vs_cached": float(max_diff),
                "top1_attn_mean": float(np.mean(top1_ws)),
                "top1_attn_median": float(np.median(top1_ws)),
                "norm_entropy_mean": float(np.mean(norm_hs)),
                "norm_entropy_median": float(np.median(norm_hs)),
                "pre_rank_mean": float(pr_arr.mean()),
                "pre_rank_median": float(np.median(pr_arr)),
                "pre_rank_p90": float(np.percentile(pr_arr, 90, method="linear")),
                "frac_reranked_gt1": float((pr_arr > 1).mean()),
                "frac_reranked_gt5": float((pr_arr > 5).mean()),
                "frac_reranked_gt10": float((pr_arr > 10).mean()),
                "spearman_idf_taste_vs_attn_mean": float(np.mean(rhos)) if rhos else float("nan"),
                "spearman_idf_taste_vs_attn_median": float(np.median(rhos)) if rhos else float("nan"),
            }

        all_f = list(range(dataset.n_foods))
        rows.append(_summarize_subset("rep16_all4views", rep16_idx, [0, 1, 2, 3], exclude_singleton=False))
        rows.append(_summarize_subset("all683_all4views_incl_singleton", all_f, [0, 1, 2, 3], exclude_singleton=False))
        rows.append(_summarize_subset("all682_all4views_excl_singleton", all_f, [0, 1, 2, 3], exclude_singleton=True))
        for t, t_name in enumerate(TASTE_NAMES):
            rows.append(_summarize_subset(f"all682_view_{t_name}", all_f, [t], exclude_singleton=True))

    df = pd.DataFrame(rows)
    # Append 5-seed mean summary rows (seed = -1) for quick reading
    agg_rows = []
    for (scope, ex_s), grp in df.groupby(["scope", "exclude_singleton"], as_index=False):
        r_agg = {"seed": -1, "scope": f"{scope}__5SEED_MEAN", "exclude_singleton": bool(ex_s)}
        for col in df.columns:
            if col in ("seed", "scope", "exclude_singleton"):
                continue
            r_agg[col] = float(grp[col].mean())
        agg_rows.append(r_agg)
    df_all = pd.concat([df, pd.DataFrame(agg_rows)], ignore_index=True)
    df_all.to_csv(out_csv, index=False)
    logger.info("Saved attention reranking & denominator audit (%d rows) to %s", len(df_all), out_csv)
    return df_all


# ---------------------------------------------------------------------------
# Section 5.3: Headline Fusion OOV, LogReg Block Weights & SMILES Overlap Audit
# ---------------------------------------------------------------------------


def _eval_concat200_logreg_block_weights(
    E_tr: np.ndarray,
    y_true: np.ndarray,
    n_splits: int = 3,
    n_repeats: int = 5,
    cv_random_state: int = 42,
) -> dict[str, float]:
    """Fit L2 LogisticRegressionCV-style probes on Concat200 [0..99 sparse || 100..199 mol] and log block norms."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=cv_random_state)
    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    sparse_norms = []
    mol_norms = []
    sparse_shares = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for tr_i, _ in rskf.split(E_tr, y_true):
            X_tr = E_tr[tr_i]
            y_tr = y_true[tr_i]
            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            # Match evaluate.py inner 2-fold C selection
            inner = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            best_c, best_sc = 1.0, -1.0
            for c_val in c_grid:
                sc_list = []
                for itr, iva in inner.split(X_tr_s, y_tr):
                    clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs", random_state=42)
                    clf.fit(X_tr_s[itr], y_tr[itr])
                    sc_list.append(float((clf.predict(X_tr_s[iva]) == y_tr[iva]).mean()))
                m_sc = float(np.mean(sc_list))
                if m_sc > best_sc:
                    best_sc, best_c = m_sc, c_val
            clf_f = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs", random_state=42)
            clf_f.fit(X_tr_s, y_tr)
            W = clf_f.coef_  # (30, 200)
            w_sp = float(np.linalg.norm(W[:, :100], ord="fro"))
            w_mo = float(np.linalg.norm(W[:, 100:], ord="fro"))
            sparse_norms.append(w_sp)
            mol_norms.append(w_mo)
            sparse_shares.append(float((w_sp ** 2) / (w_sp ** 2 + w_mo ** 2 + 1e-12)))

    return {
        "w_sparse_fro_mean": float(np.mean(sparse_norms)),
        "w_mol_fro_mean": float(np.mean(mol_norms)),
        "sparse_energy_share_mean": float(np.mean(sparse_shares)),
        "sparse_energy_share_std": float(np.std(sparse_shares, ddof=1)),
    }


def run_oov_fusion_and_overlap_audit(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    oov_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    out_csv: Path = AUDIT_DIR / "oov_fusion_and_overlap_audit.csv",
) -> pd.DataFrame:
    """Evaluate Headline Fusion on Scenario B OOV, LogReg sparse/mol block weights, and SMILES overlap."""
    ensure_audit_dirs(AUDIT_DIR)
    V = dataset.n_compounds
    molf_f32 = np.asarray(molformer_emb, dtype=np.float32)
    X_full = dataset.presence_csr

    # 1. Non-isomeric duplicate SMILES pairs audit
    smiles_noniso = dataset.get_canonical_smiles(isomeric=False, use_cache=True)
    smi_to_indices: dict[str, list[int]] = {}
    for idx, smi in enumerate(smiles_noniso):
        smi_to_indices.setdefault(smi, []).append(idx)
    dup_groups = {s: idxs for s, idxs in smi_to_indices.items() if len(idxs) > 1}
    dup_pairs_desc = []
    for smi, idxs in sorted(dup_groups.items()):
        desc = " / ".join(f"{dataset.compound_ids[i]}({dataset.compound_names[i]})" for i in idxs)
        dup_pairs_desc.append(f"[{desc}]")
    n_dup_groups = len(dup_groups)
    dup_groups_csv = out_csv.parent / "dup_noniso_groups.csv"
    pd.DataFrame(
        {"group_id": range(len(dup_pairs_desc)), "compounds": dup_pairs_desc}
    ).to_csv(dup_groups_csv, index=False)

    # 2. External VirtuousMultiTaste train SMILES file check
    ext_path = REPO_ROOT / "data" / "external" / "virtuous_train_smiles.csv"
    if ext_path.exists():
        from rdkit import Chem

        df_ext = pd.read_csv(ext_path)
        smi_col = [c for c in df_ext.columns if "smiles" in c.lower()][0]
        ext_iso, ext_noniso = set(), set()
        for smi in df_ext[smi_col].dropna().astype(str):
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                ext_iso.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=True))
                ext_noniso.add(Chem.MolToSmiles(m, canonical=True, isomericSmiles=False))
        foodb_iso = set(dataset.get_canonical_smiles(isomeric=True, use_cache=True))
        foodb_noniso = set(smiles_noniso)
        virt_overlap_str = (
            f"iso_overlap={len(foodb_iso & ext_iso)}/{len(foodb_iso)}; "
            f"noniso_overlap={len(foodb_noniso & ext_noniso)}/{len(foodb_noniso)}"
        )
    else:
        virt_overlap_str = "virtuous_train_file_not_provided"

    # 3. In-catalog full-dataset Concat200 LogReg block weights
    E_incat_concat, fids = _load_embedding_any_phase_including_kbs(
        "Fusion__TasteTFIDF100_MoLFormerIDFTastePCA100_Concat200__seed42"
    )
    assert fids == dataset.food_ids
    incat_w = _eval_concat200_logreg_block_weights(E_incat_concat, dataset.y_true, n_splits=3, n_repeats=10)

    # 4. Scenario B (100% disjoint OOV) across 5 seeds for headline fusions + Concat200 block weights + dup-pair crossing
    rows: list[dict] = []
    rows.append(
        {
            "section": "incatalog_concat200_weights",
            "model": "Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_Concat200",
            "oov_seed": -1,
            "eval_subset": "in_catalog_3x10",
            "logreg_macro_f1": float("nan"),
            "logreg_weighted_f1": float("nan"),
            "logreg_top3_acc": float("nan"),
            "knn_cosine_k5_macro_f1": float("nan"),
            "w_sparse_fro": incat_w["w_sparse_fro_mean"],
            "w_mol_fro": incat_w["w_mol_fro_mean"],
            "sparse_energy_share": incat_w["sparse_energy_share_mean"],
            "n_dup_noniso_groups": int(n_dup_groups),
            "n_dup_groups_crossing_split": -1,
            "virtuous_train_overlap": virt_overlap_str,
        }
    )

    for s in oov_seeds:
        mask_a, mask_b = split_vocabulary_disjoint_halves(V, seed=s)
        idf_info = compute_seen_only_idf(X_full, mask_a)
        X_a = _restrict_presence_to_mask(X_full, mask_a)
        X_b = _restrict_presence_to_mask(X_full, mask_b)
        nonempty_b = np.asarray(X_b.sum(axis=1)).ravel() > 0

        # Count how many duplicate non-isomeric SMILES groups have >=1 member in V_A AND >=1 in V_B
        n_cross = 0
        for idxs in dup_groups.values():
            in_a = any(bool(mask_a[i]) for i in idxs)
            in_b = any(bool(mask_b[i]) for i in idxs)
            if in_a and in_b:
                n_cross += 1

        # Sparse TasteTFIDF (100D & 75D) fitted strictly on V_A; on disjoint V_B -> exact zeros
        M_a, _ = build_sparse_4view_block_matrix(X_a, idf_info["idf_naive_full"], dataset.taste_probs)
        Z_sp100_a = TruncatedSVD(n_components=100, random_state=42).fit_transform(M_a).astype(np.float32)
        Z_sp100_b = np.zeros_like(Z_sp100_a)
        Z_sp75_a = TruncatedSVD(n_components=75, random_state=42).fit_transform(M_a).astype(np.float32)
        Z_sp75_b = np.zeros_like(Z_sp75_a)

        # Molecular MoLFormer_IDFTastePool_PCA100 fitted strictly on V_A, transformed on V_B with MedianOOV
        E_m_a = _mol_4view_pool_f32(X_a, molf_f32, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
        E_m_b = _mol_4view_pool_f32(X_b, molf_f32, dataset.taste_probs, idf_full=idf_info["idf_median_full"])
        pca_m = PCA(n_components=100, whiten=False, random_state=42)
        Z_m_a = pca_m.fit_transform(l2_normalize(E_m_a).astype(np.float64)).astype(np.float32)
        Z_m_b = pca_m.transform(l2_normalize(E_m_b).astype(np.float64)).astype(np.float32)

        # 1. Concat200 [L2(TasteTFIDF100) || L2(MoLFormer_PCA100)]
        C200_a = np.concatenate([l2_normalize(Z_sp100_a), l2_normalize(Z_m_a)], axis=1).astype(np.float32)
        C200_b = np.concatenate([l2_normalize(Z_sp100_b), l2_normalize(Z_m_b)], axis=1).astype(np.float32)
        w_s = _eval_concat200_logreg_block_weights(C200_a, dataset.y_true, n_splits=3, n_repeats=5)

        # 2. Headline JointPCA100 (Taste100 + MoLF PCA100)
        pca_j100 = PCA(n_components=100, whiten=False, random_state=42)
        J100_a = pca_j100.fit_transform(C200_a.astype(np.float64)).astype(np.float32)
        J100_b = pca_j100.transform(C200_b.astype(np.float64)).astype(np.float32)

        # 3. Taste75 + MoLF PCA100 JointPCA100
        C175_a = np.concatenate([l2_normalize(Z_sp75_a), l2_normalize(Z_m_a)], axis=1).astype(np.float64)
        C175_b = np.concatenate([l2_normalize(Z_sp75_b), l2_normalize(Z_m_b)], axis=1).astype(np.float64)
        pca_j75 = PCA(n_components=100, whiten=False, random_state=42)
        J75_a = pca_j75.fit_transform(C175_a).astype(np.float32)
        J75_b = pca_j75.transform(C175_b).astype(np.float32)

        for m_name, Ea, Eb in (
            ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", J100_a, J100_b),
            ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_Concat200", C200_a, C200_b),
            ("Fusion::TasteTFIDF75_MoLFormerIDFTastePCA100_JointPCA100", J75_a, J75_b),
        ):
            frows = evaluate_asymmetric_probes(
                Ea, Eb, dataset.y_true, dataset.n_classes,
                test_nonempty_mask=nonempty_b, n_splits=3, n_repeats=5, cv_random_state=42,
            )
            df_f = pd.DataFrame(frows)
            for sub_name, grp in df_f.groupby("eval_subset"):
                rows.append(
                    {
                        "section": "scenario_B_disjoint_oov",
                        "model": m_name,
                        "oov_seed": int(s),
                        "eval_subset": str(sub_name),
                        "logreg_macro_f1": float(grp["logreg_macro_f1"].mean()),
                        "logreg_weighted_f1": float(grp["logreg_weighted_f1"].mean()),
                        "logreg_top3_acc": float(grp["logreg_top3_acc"].mean()),
                        "knn_cosine_k5_macro_f1": float(grp["knn_cosine_k5_macro_f1"].mean()),
                        "w_sparse_fro": w_s["w_sparse_fro_mean"] if "Concat200" in m_name else float("nan"),
                        "w_mol_fro": w_s["w_mol_fro_mean"] if "Concat200" in m_name else float("nan"),
                        "sparse_energy_share": w_s["sparse_energy_share_mean"] if "Concat200" in m_name else float("nan"),
                        "n_dup_noniso_groups": int(n_dup_groups),
                        "n_dup_groups_crossing_split": int(n_cross),
                        "virtuous_train_overlap": virt_overlap_str,
                    }
                )
        logger.info(
            "OOV Fusion seed=%d: dup_crossing=%d/%d | Concat200 sparse_energy_share=%.3f (||W_sp||=%.2f vs ||W_mol||=%.2f)",
            s, n_cross, n_dup_groups, w_s["sparse_energy_share_mean"], w_s["w_sparse_fro_mean"], w_s["w_mol_fro_mean"],
        )

    df_all = pd.DataFrame(rows)
    df_all.to_csv(out_csv, index=False)
    return df_all


# ---------------------------------------------------------------------------
# Section 5.4: Unified 146-Configuration Master Table
# ---------------------------------------------------------------------------


def _infer_embedding_dim(fam: str, var: str, seed: int = 42) -> int:
    """Resolve exact embedding dimensionality from cached .npz files first, falling back to variant naming."""
    stem = f"{fam}__{var}__seed{seed}"
    for d in (
        KBS_EMBEDDINGS_DIR,
        OPT_A_EMBEDDINGS_DIR,
        FINAL_REV_EMBEDDINGS_DIR,
        PHASE3_EMBEDDINGS_DIR,
        PHASE2_5_EMBEDDINGS_DIR,
        PHASE2_EMBEDDINGS_DIR,
    ):
        p = d / f"{stem}.npz"
        if p.exists():
            arr = np.load(p, allow_pickle=True)["embeddings"]
            return int(arr.shape[1])

    # Fallback pattern inference
    if var == "AnnotationDensity_1D":
        return 1
    if var == "TasteProfile_4D":
        return 4
    if var.startswith("Morgan_"):
        if "PCA100" in var:
            return 100
        if "IDFTaste" in var or "4View" in var:
            return 8192
        return 2048
    if var.startswith("ChemBERTa_"):
        if "PCA200" in var:
            return 200
        if "PCA100" in var:
            return 100
        if any(k in var for k in ("TasteWeighted", "IDFTaste", "4View")):
            return 1536
        return 384
    if var.startswith("MoLFormer_"):
        if "PCA200" in var:
            return 200
        if "PCA100" in var:
            return 100
        if any(k in var for k in ("TasteWeighted", "IDFTaste", "4View")):
            return 3072
        return 768
    m_cbow = re.search(r"_d(\d+)_w\d+_", var)
    if fam == "CBOW" and m_cbow:
        return 4 * int(m_cbow.group(1))
    m_d = re.search(r"(?:_d|PCA|Concat)(\d+)", var)
    if m_d:
        return int(m_d.group(1))
    return -1


def _infer_config_flags(fam: str, var: str) -> dict[str, object]:
    v_low = var.lower()
    uses_idf = any(k in v_low for k in ("tfidf", "idf", "mvcv2", "tasteformer_v2", "mvc_loo", "mvc_random", "mvc_physchem", "mvc_primary", "normbiadj", "lightgcn", "bipartitegae", "cg_"))
    uses_taste = (
        any(k in v_low for k in ("taste", "tasteformer", "mvc_loo", "mvc_primary"))
        and not any(k in v_low for k in ("random4v", "physchem4v", "randomsimplex", "random_order", "fixed_order", "notaste"))
    )
    if "cg_soft1" in v_low:
        gating = "conf_soft1"
    elif "cg_soft2" in v_low:
        gating = "conf_soft2"
    elif "cg_ent" in v_low:
        gating = "conf_ent"
    elif "cg_hard050" in v_low:
        gating = "conf_hard050"
    elif "nogate" in v_low or "mvc_loo" in v_low or "mvc_random" in v_low or "mvc_physchem" in v_low or "mvc_primary" in v_low:
        gating = "ungated"
    elif "tasteformer_v2" in v_low:
        gating = "residual_sigmoid_gate"
    else:
        gating = "none"

    if "dotpma_unscaled" in v_low:
        pooling = "dot_pma_unscaled"
    elif "dotpma_tempmatched" in v_low:
        pooling = "dot_pma_temp_matched"
    elif fam == "Transformer":
        pooling = "scaled_cosine_pma" if ("v2" in v_low or "mvc_loo" in v_low or "mvc_random" in v_low or "mvc_physchem" in v_low or "mvc_primary" in v_low or "cg_" in v_low) else "dot_pma"
    elif "jointpca" in v_low:
        pooling = "joint_pca"
    elif "concat" in v_low:
        pooling = "concat"
    elif "idftastepool" in v_low or "idftaste" in v_low:
        pooling = "idf_taste_4view"
    elif "idfpool" in v_low:
        pooling = "idf_mean"
    elif "meanpool" in v_low or v_low.endswith("_mean"):
        pooling = "mean"
    elif v_low.endswith("_sum"):
        pooling = "sum"
    elif "tasteweighted" in v_low or v_low.endswith("_taste_weighted"):
        pooling = "taste_weighted_4view"
    elif "randomsimplex" in v_low or "physchem4view" in v_low or "random4v" in v_low or "physchem4v" in v_low:
        pooling = "nontaste_4view"
    elif "nmf" in v_low:
        pooling = "nmf"
    elif "svd" in v_low or "lightgcn" in v_low or "gae" in v_low:
        pooling = "spectral_or_graph"
    else:
        pooling = "direct"

    return {"uses_idf": bool(uses_idf), "uses_taste": bool(uses_taste), "gating": gating, "pooling": pooling}


def build_master_146_configs_table(
    out_csv: Path = AUDIT_DIR / "master_all_146_configs.csv",
) -> pd.DataFrame:
    """Merge all 146 distinct benchmarked configurations across all phases into one canonical CSV."""
    ensure_audit_dirs(AUDIT_DIR)
    records: dict[tuple[str, str], dict] = {}

    def _add_from_probes_ret_clust(
        p_df: pd.DataFrame,
        r_df: pd.DataFrame,
        c_df: pd.DataFrame,
        source_phase: str,
    ) -> None:
        lr = p_df[p_df["probe_type"] == "logreg"].groupby(["model_family", "variant"], as_index=False).agg(
            n_seeds=("seed", "nunique"),
            logreg_macro_f1=("macro_f1", "mean"),
            logreg_weighted_f1=("weighted_f1", "mean"),
            logreg_top3_acc=("top3_acc", "mean"),
        )
        kn = p_df[p_df["probe_type"] == "knn_cosine_k5"].groupby(["model_family", "variant"], as_index=False).agg(
            knn_cosine_k5_macro_f1=("macro_f1", "mean"),
        )
        ret = r_df.groupby(["model_family", "variant"], as_index=False).agg(
            loo_p_at_5=("p_at_5", "mean"),
            loo_map=("map", "mean"),
        )
        c_sc = c_df[
            (c_df["algorithm"] == "spectral_cosine") & (c_df["metric_space"] == "cosine")
        ]
        if "k_requested" in c_sc.columns:
            c_sc = c_sc[c_sc["k_requested"] == 30]
        cl = c_sc.groupby(["model_family", "variant"], as_index=False).agg(
            spectral_k30_ari=("ari", "mean"),
            spectral_k30_ami=("ami", "mean"),
            spectral_k30_mapped_macro_f1=("mapped_macro_f1", "mean"),
        )
        merged = lr.merge(kn, on=["model_family", "variant"], how="left").merge(
            ret, on=["model_family", "variant"], how="left"
        ).merge(cl, on=["model_family", "variant"], how="left")

        for _, r in merged.iterrows():
            key = (str(r["model_family"]), str(r["variant"]))
            if key in records:
                continue
            flags = _infer_config_flags(key[0], key[1])
            records[key] = {
                "source_phase": source_phase,
                "model_family": key[0],
                "variant": key[1],
                "embedding_dim": _infer_embedding_dim(key[0], key[1]),
                **flags,
                "n_seeds": int(r["n_seeds"]),
                "logreg_macro_f1": float(r["logreg_macro_f1"]),
                "logreg_weighted_f1": float(r["logreg_weighted_f1"]),
                "logreg_top3_acc": float(r["logreg_top3_acc"]),
                "knn_cosine_k5_macro_f1": float(r["knn_cosine_k5_macro_f1"]),
                "loo_p_at_5": float(r["loo_p_at_5"]),
                "loo_map": float(r["loo_map"]),
                "spectral_k30_ari": float(r["spectral_k30_ari"]),
                "spectral_k30_ami": float(r["spectral_k30_ami"]),
                "spectral_k30_mapped_macro_f1": float(r["spectral_k30_mapped_macro_f1"]),
            }

    # 1. Phase 2 + 2.5 + 3 (106 configs)
    _add_from_probes_ret_clust(
        pd.read_csv(PHASE3_DIR / "probes_summary_all.csv"),
        pd.read_csv(PHASE3_DIR / "retrieval_summary_all.csv"),
        pd.read_csv(PHASE3_DIR / "clustering_single_partition_k30.csv"),
        source_phase="phase2_to_3",
    )

    # 2. Final Revision (+10 configs = 116)
    _add_from_probes_ret_clust(
        pd.read_csv(FINAL_REV_DIR / "probes_final_rev.csv"),
        pd.read_csv(FINAL_REV_DIR / "retrieval_final_rev.csv"),
        pd.read_csv(FINAL_REV_DIR / "clustering_final_rev.csv"),
        source_phase="final_revision",
    )

    # 3. Option A Block 1 (+11 configs = 127) and Block 2 MVC Controls (+5 new = 132)
    for fname, src in (
        (OPT_A_DIR / "baselines_opt_a_summary.csv", "option_a_baselines"),
        (OPT_A_DIR / "mvc_controls_summary.csv", "option_a_mvc_controls"),
        (KBS_DIR / "conf_gate_summary.csv", "kbs_closing_conf_gate"),
    ):
        df_s = pd.read_csv(fname)
        for _, r in df_s.iterrows():
            key = (str(r["model_family"]), str(r["variant"]))
            if key in records:
                continue
            flags = _infer_config_flags(key[0], key[1])
            emb_d = int(r["embedding_dim"]) if "embedding_dim" in df_s.columns else _infer_embedding_dim(key[0], key[1])
            records[key] = {
                "source_phase": src,
                "model_family": key[0],
                "variant": key[1],
                "embedding_dim": emb_d,
                **flags,
                "n_seeds": int(r["n_seeds"]),
                "logreg_macro_f1": float(r["logreg_macro_f1"]),
                "logreg_weighted_f1": float(r["logreg_weighted_f1"]),
                "logreg_top3_acc": float(r["logreg_top3_acc"]),
                "knn_cosine_k5_macro_f1": float(r["knn_cosine_k5_macro_f1"]),
                "loo_p_at_5": float(r["loo_p_at_5"]),
                "loo_map": float(r["loo_map"]),
                "spectral_k30_ari": float(r["spectral_k30_ari"]),
                "spectral_k30_ami": float(r["spectral_k30_ami"]),
                "spectral_k30_mapped_macro_f1": float(r["spectral_k30_mapped_macro_f1"]),
            }

    df_m = pd.DataFrame(list(records.values()))
    df_m = df_m.sort_values(["logreg_macro_f1", "spectral_k30_ami"], ascending=[False, False]).reset_index(drop=True)
    df_m.insert(0, "config_id", [f"CFG_{i + 1:03d}" for i in range(len(df_m))])

    # Exact schema & assertions
    col_order = [
        "config_id",
        "source_phase",
        "model_family",
        "variant",
        "embedding_dim",
        "uses_idf",
        "uses_taste",
        "gating",
        "pooling",
        "n_seeds",
        "logreg_macro_f1",
        "logreg_weighted_f1",
        "logreg_top3_acc",
        "knn_cosine_k5_macro_f1",
        "loo_p_at_5",
        "loo_map",
        "spectral_k30_ari",
        "spectral_k30_ami",
        "spectral_k30_mapped_macro_f1",
    ]
    df_m = df_m[col_order]
    assert len(df_m) == 146, f"Expected exactly 146 unique configurations, got {len(df_m)}"
    assert df_m["config_id"].nunique() == 146
    assert not df_m[["config_id", "model_family", "variant", "logreg_macro_f1"]].isna().any().any()

    df_m.to_csv(out_csv, index=False)
    logger.info("Saved unified master_all_146_configs.csv (%d rows) to %s", len(df_m), out_csv)
    return df_m
