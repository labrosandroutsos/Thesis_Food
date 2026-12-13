"""KBS Closing Pass Block 3: 50-Subsample Stability Completion, Targeted Panels & OOV Alignment.

Strictly isolated under `results/kbs_closing/` (zero edits to prior phases).

Implements:
1. 50-Subsample Clustering Stability (exact same 50 stratified 85% subsamples, seeds 0..49,
   581/683 foods) adding 6 new models + 12 paired comparisons (AMI, Map-F1, ARI).
2. Targeted Metabolomics Panels (`SharedPanel_Top200`, `SharedPanel_Top500`,
   `FreqRanked_PerFood200`, plus `Random_M200` 5 seeds) adding 6 new models/controls,
   Nadeau-Bengio & Bayesian paired tests, and 25-subsample clustering stability on panels.
3. OOV Scenario A (0/25/50/75%) & Scenario B (100% disjoint, 5 seeds) for
   `BipartiteGraph::LightGCN_2Hop_d100` and `MolEncoder::CG_Soft2_MoLFormer_IDFTaste_MedianOOV`.
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import evaluate_probes, evaluate_retrieval
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_EMBEDDINGS_DIR,
    build_sparse_4view_block_matrix,
)
from food_embeddings.diagnostics import (
    _partition_size_and_purity_stats,
    _spectral_cosine_partition,
)
from food_embeddings.confidence_gating import (
    KBS_CACHE_DIR,
    KBS_DIR,
    KBS_EMBEDDINGS_DIR,
    compute_confidence_gated_weights,
    ensure_kbs_dirs,
)
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_DIR,
    OPT_A_EMBEDDINGS_DIR,
    build_symmetric_norm_bipartite_adj,
)
from food_embeddings.inductive_and_panels import (
    _mol_4view_pool_f32,
    build_freq_ranked_per_food_dataset,
    build_shared_panel_dataset,
)
from food_embeddings.stability_and_runtime import draw_stratified_subsamples
from food_embeddings.idf_and_transformer import compute_smooth_idf
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_EMBEDDINGS_DIR,
    PHASE3_EMBEDDINGS_DIR,
    build_subsampled_dataset,
    compute_random_4simplex,
    load_phase3_embedding,
)
from food_embeddings.oov import (
    _mol_mean_pool,
    _restrict_presence_to_mask,
    compute_seen_only_idf,
    evaluate_asymmetric_probes,
    split_vocabulary_disjoint_halves,
    split_vocabulary_holdout,
)
from food_embeddings.bayesian_stats_and_ami import nadeau_bengio_and_bayesian_test
from food_embeddings.ablation_pipeline import _eval_single_model_summary_for_control
from food_embeddings.utils import DEFAULT_SEEDS, l2_normalize

logger = logging.getLogger(__name__)

# 6 new models for 50-subsample stability
STABILITY_NEW_6_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("RDKit2D", "RDKit2D_IDFTastePool_PCA100", (42,)),
    ("BipartiteGraph", "LightGCN_2Hop_d100", (42,)),
    ("Baseline", "Taste_TFIDF_NMF_d75", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d100", (42,)),
    ("Baseline", "CG_Soft2_Taste_TFIDF_SVD_d75", (42,)),
    ("MolEncoder", "CG_Soft2_MoLFormer_IDFTaste_PCA100", (42,)),
)

# 8 reference models from Option A needed for exact paired diffs on the same 50 subsamples
STABILITY_REF_8_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "ChemBERTa_IDFTastePool_PCA200", (42,)),
    ("MorganECFP4", "Morgan_IDFTastePool_PCA100", (42,)),
    ("Baseline", "PhysChem4V_TFIDF_SVD_d100", (42,)),
    ("Baseline", "TFIDF_SVD_d100", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d75", (42,)),
    ("Baseline", "Random4V_TFIDF_SVD_d75", DEFAULT_SEEDS),
)

STABILITY_EXTENDED_PAIRS: tuple[tuple[str, str], ...] = (
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "RDKit2D::RDKit2D_IDFTastePool_PCA100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "BipartiteGraph::LightGCN_2Hop_d100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Baseline::Taste_TFIDF_NMF_d75"),
    ("MolEncoder::MoLFormer_IDFTastePool_PCA100", "RDKit2D::RDKit2D_IDFTastePool_PCA100"),
    ("MolEncoder::MoLFormer_IDFTastePool_PCA100", "BipartiteGraph::LightGCN_2Hop_d100"),
    ("MolEncoder::ChemBERTa_IDFTastePool_PCA200", "MorganECFP4::Morgan_IDFTastePool_PCA100"),
    ("MolEncoder::ChemBERTa_IDFTastePool_PCA200", "RDKit2D::RDKit2D_IDFTastePool_PCA100"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d100", "Baseline::PhysChem4V_TFIDF_SVD_d100"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d100", "Baseline::TFIDF_SVD_d100"),
    ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d75", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
    ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d75", "Baseline::Random4V_TFIDF_SVD_d75"),
    ("MolEncoder::CG_Soft2_MoLFormer_IDFTaste_PCA100", "MolEncoder::MoLFormer_IDFTastePool_PCA100"),
)


def _load_embedding_any_phase_including_kbs(stem: str) -> tuple[np.ndarray, list[str]]:
    """Search KBS Closing, Option A, Final Rev, Phase 3, Phase 2.5, and Phase 2 caches read-only."""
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
            return load_phase3_embedding(stem, cache_dir=d)
    raise FileNotFoundError(f"Embedding not found in any phase cache: {stem}")


def _kbs_subsample_worker(
    fam: str,
    var: str,
    seeds: tuple[int, ...],
    subsamples: list[np.ndarray],
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    key = f"{fam}::{var}"
    seed_embs = []
    for s in seeds:
        X, fids = _load_embedding_any_phase_including_kbs(f"{fam}__{var}__seed{s}")
        assert fids == expected_food_ids
        seed_embs.append(X)

    B = len(subsamples)
    ami_b = np.zeros(B, dtype=np.float64)
    ari_b = np.zeros(B, dtype=np.float64)
    mf1_b = np.zeros(B, dtype=np.float64)
    kact_b = np.zeros(B, dtype=np.float64)

    for b, idx in enumerate(subsamples):
        y_sub = y_true[idx]
        s_ami, s_ari, s_mf1, s_ka = [], [], [], []
        for X in seed_embs:
            yp = _spectral_cosine_partition(X[idx], k=30)
            st = _partition_size_and_purity_stats(y_sub, yp, n_classes)
            s_ami.append(st["ami"])
            s_ari.append(st["ari"])
            s_mf1.append(st["mapped_macro_f1"])
            s_ka.append(float(len(np.unique(yp))))
        ami_b[b] = float(np.mean(s_ami))
        ari_b[b] = float(np.mean(s_ari))
        mf1_b[b] = float(np.mean(s_mf1))
        kact_b[b] = float(np.mean(s_ka))

    return key, ami_b, ari_b, mf1_b, kact_b


# ---------------------------------------------------------------------------
# Section 5.1: 50-Subsample Stability Completion
# ---------------------------------------------------------------------------


def run_stability_extended(
    dataset: FoodDataset,
    n_subsamples: int = 50,
    frac: float = 0.85,
    n_workers: int = 6,
    out_summary_csv: Path = KBS_DIR / "stability_extended_summary.csv",
    out_paired_csv: Path = KBS_DIR / "stability_extended_paired.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run exact 50-subsample Spectral Cosine stability for 6 new models + 12 paired comparisons."""
    ensure_kbs_dirs(KBS_DIR)
    subsamples = draw_stratified_subsamples(dataset.y_true, n_subsamples=n_subsamples, frac=frac)

    all_to_run = list(STABILITY_NEW_6_MODELS) + list(STABILITY_REF_8_MODELS)
    cache_pkl = KBS_CACHE_DIR / "stability_extended_stores.pkl"
    stores: dict[str, dict[str, np.ndarray]] = {}
    if cache_pkl.exists():
        with open(cache_pkl, "rb") as fh:
            stores = pickle.load(fh)

    missing_specs = [sp for sp in all_to_run if f"{sp[0]}::{sp[1]}" not in stores]
    if missing_specs:
        logger.info("Computing 50-subsample stability for %d models across %d workers...", len(missing_specs), min(n_workers, 6))
        with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(missing_specs))) as ex:
            futs = [
                ex.submit(
                    _kbs_subsample_worker, fam, var, seeds, subsamples,
                    dataset.food_ids, dataset.y_true, dataset.n_classes,
                )
                for fam, var, seeds in missing_specs
            ]
            for fut in as_completed(futs):
                key, ami_b, ari_b, mf1_b, kact_b = fut.result()
                stores[key] = {"ami": ami_b, "ari": ari_b, "mf1": mf1_b, "kact": kact_b}
                logger.info(
                    "Stability [%s]: AMI=%.4f +- %.4f [%.4f, %.4f] | MapF1=%.4f",
                    key, ami_b.mean(), ami_b.std(ddof=1),
                    np.percentile(ami_b, 2.5), np.percentile(ami_b, 97.5), mf1_b.mean(),
                )
        with open(cache_pkl, "wb") as fh:
            pickle.dump(stores, fh)

    # Summarize 6 new models and merge with Option A's 11 models (read-only)
    new_keys = {f"{f}::{v}" for f, v, _ in STABILITY_NEW_6_MODELS}
    new_rows: list[dict] = []
    for key in sorted(new_keys):
        st = stores[key]
        ami_b, ari_b, mf1_b, kact_b = st["ami"], st["ari"], st["mf1"], st["kact"]
        new_rows.append(
            {
                "model_key": key,
                "n_subsamples": int(n_subsamples),
                "n_foods_per_subsample": int(len(subsamples[0])),
                "k_actual_mean": float(kact_b.mean()),
                "ami_mean": float(ami_b.mean()),
                "ami_std": float(ami_b.std(ddof=1)),
                "ami_p025": float(np.percentile(ami_b, 2.5)),
                "ami_p975": float(np.percentile(ami_b, 97.5)),
                "ari_mean": float(ari_b.mean()),
                "ari_std": float(ari_b.std(ddof=1)),
                "ari_p025": float(np.percentile(ari_b, 2.5)),
                "ari_p975": float(np.percentile(ari_b, 97.5)),
                "mapped_macro_f1_mean": float(mf1_b.mean()),
                "mapped_macro_f1_std": float(mf1_b.std(ddof=1)),
                "mapped_macro_f1_p025": float(np.percentile(mf1_b, 2.5)),
                "mapped_macro_f1_p975": float(np.percentile(mf1_b, 97.5)),
            }
        )

    df_opt_a = pd.read_csv(OPT_A_DIR / "subsampling_clustering_stability.csv")
    df_sum = (
        pd.concat([df_opt_a, pd.DataFrame(new_rows)], ignore_index=True)
        .drop_duplicates(subset=["model_key"], keep="last")
        .sort_values("ami_mean", ascending=False)
        .reset_index(drop=True)
    )
    df_sum.to_csv(out_summary_csv, index=False)

    # 12 paired comparisons across AMI, Map-F1, ARI
    paired_rows: list[dict] = []
    for m_a, m_b in STABILITY_EXTENDED_PAIRS:
        for metric_label, m_key in (("AMI_k30", "ami"), ("Mapped_Macro_F1_k30", "mf1"), ("ARI_k30", "ari")):
            va = stores[m_a][m_key]
            vb = stores[m_b][m_key]
            diff = va - vb
            p025 = float(np.percentile(diff, 2.5))
            p975 = float(np.percentile(diff, 97.5))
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
    logger.info("Saved extended stability summary (%d models) & paired diffs (%d rows).", len(df_sum), len(df_paired))
    return df_sum, df_paired


# ---------------------------------------------------------------------------
# Section 5.2: Targeted Metabolomics Panels + Stats + 25-Subsample Stability
# ---------------------------------------------------------------------------


def _build_panel_lightgcn_2hop(presence_csr: sparse.csr_matrix, idf: np.ndarray, d: int = 100) -> np.ndarray:
    """Build LightGCN_2Hop_d100 on any panel presence matrix (zero-row safe)."""
    A_tilde = build_symmetric_norm_bipartite_adj(presence_csr, idf)
    eff_d = min(d, A_tilde.shape[0] - 1, A_tilde.shape[1] - 1)
    Z0 = TruncatedSVD(n_components=eff_d, random_state=42).fit_transform(A_tilde).astype(np.float32)
    E0 = l2_normalize(Z0)
    E_c1 = (A_tilde.T @ E0.astype(np.float64)).astype(np.float64)
    E_f2 = (A_tilde @ E_c1).astype(np.float32)
    return l2_normalize(0.5 * E0 + 0.5 * l2_normalize(E_f2)).astype(np.float32)


def _build_panel_mol_idf_pool(presence_csr: sparse.csr_matrix, mol_emb_f32: np.ndarray, idf: np.ndarray) -> np.ndarray:
    """Zero-copy float32 IDF-weighted mean pool of frozen molecular embeddings (empty-food safe)."""
    X = presence_csr.astype(np.float32)
    W_idf = X.multiply(np.asarray(idf, dtype=np.float32)).tocsr()
    denom = np.asarray(W_idf.sum(axis=1)).ravel().astype(np.float32)
    out = np.zeros((X.shape[0], mol_emb_f32.shape[1]), dtype=np.float32)
    pos = denom > 1e-12
    if pos.any():
        out[pos] = ((W_idf[pos] @ mol_emb_f32) / denom[pos, None]).astype(np.float32)
    return out


def _build_panel_taste_nmf75(
    presence_csr: sparse.csr_matrix,
    idf: np.ndarray,
    taste_probs: np.ndarray,
    max_iter: int = 500,
) -> np.ndarray:
    """Build Taste_TFIDF_NMF_d75 restricting strictly to active columns to keep coordinate descent fast."""
    col_nnz = np.asarray(presence_csr.sum(axis=0)).ravel() > 0
    X_act = presence_csr[:, col_nnz].tocsr()
    idf_act = idf[col_nnz]
    tp_act = taste_probs[col_nnz]
    M_taste, _ = build_sparse_4view_block_matrix(X_act, idf_act, tp_act)
    eff_d = min(75, M_taste.shape[0] - 1, M_taste.shape[1] - 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W = NMF(n_components=eff_d, init="nndsvda", max_iter=max_iter, random_state=42).fit_transform(M_taste).astype(np.float32)
    return W


def _eval_panel_full_worker(
    panel_name: str,
    model_name: str,
    seed: int,
    X: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    n_nonempty: int,
    pct_nonempty: float,
    active_vocab: int,
    subsamples_25: Optional[list[np.ndarray]],
) -> tuple[dict, list[dict], Optional[dict]]:
    """Evaluate one (panel, model, seed) on 3x10 CV probes, retrieval, Spectral k=30, and optional 25-subsamples."""
    p_rows = evaluate_probes(X, y_true, panel_name, model_name, seed, n_classes, n_splits=3, n_repeats=10, cv_random_state=42)
    df_p = pd.DataFrame(p_rows)
    lr = df_p[df_p["probe_type"] == "logreg"]
    knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]
    ret = evaluate_retrieval(X, y_true)
    yp30 = _spectral_cosine_partition(X, k=30)
    c30 = _partition_size_and_purity_stats(y_true, yp30, n_classes)

    summary = {
        "panel": panel_name,
        "model": model_name,
        "seed": int(seed),
        "active_vocab": int(active_vocab),
        "n_nonempty_foods": int(n_nonempty),
        "pct_nonempty_foods": float(pct_nonempty),
        "logreg_macro_f1": float(lr["macro_f1"].mean()),
        "logreg_weighted_f1": float(lr["weighted_f1"].mean()),
        "logreg_top3_acc": float(lr["top3_acc"].mean()),
        "knn_k5_macro_f1": float(knn5["macro_f1"].mean()),
        "loo_map": float(ret["map"]),
        "cluster_k30_ami": float(c30["ami"]),
        "cluster_k30_mapped_macro_f1": float(c30["mapped_macro_f1"]),
        "metric_note": "cosine / spectral_cosine",
    }

    sub_dict: Optional[dict] = None
    if subsamples_25 is not None:
        B = len(subsamples_25)
        ami_b = np.zeros(B, dtype=np.float64)
        mf1_b = np.zeros(B, dtype=np.float64)
        for b, idx in enumerate(subsamples_25):
            yp_s = _spectral_cosine_partition(X[idx], k=30)
            st_s = _partition_size_and_purity_stats(y_true[idx], yp_s, n_classes)
            ami_b[b] = st_s["ami"]
            mf1_b[b] = st_s["mapped_macro_f1"]
        sub_dict = {"ami": ami_b, "mf1": mf1_b}

    return summary, p_rows, sub_dict


def run_targeted_panels_extended(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    n_workers: int = 6,
    cache_dir: Path = KBS_CACHE_DIR / "panels",
    out_extended_csv: Path = KBS_DIR / "targeted_panels_extended.csv",
    out_stats_csv: Path = KBS_DIR / "targeted_panels_stats.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extend all 3 targeted panels + Random M=200 with 6 new models/controls + panel statistical tests."""
    ensure_kbs_dirs(KBS_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    molf_f32 = np.asarray(molformer_emb, dtype=np.float32)
    w_soft2 = compute_confidence_gated_weights(dataset.taste_probs, "soft2")
    subsamples_25 = draw_stratified_subsamples(dataset.y_true, n_subsamples=25, frac=0.85)

    ds_p200, _ = build_shared_panel_dataset(dataset, top_m=200)
    ds_p500, _ = build_shared_panel_dataset(dataset, top_m=500)
    ds_freq200 = build_freq_ranked_per_food_dataset(dataset, max_compounds=200)

    targeted_specs = [
        ("SharedPanel_Top200", ds_p200),
        ("SharedPanel_Top500", ds_p500),
        ("FreqRanked_PerFood200", ds_freq200),
    ]

    # Models needed for paired panel tests (4 contrasts vs MoLFormer_IDFTastePool)
    stat_models = {
        "MolEncoder::MoLFormer_IDFTastePool",
        "MolEncoder::MoLFormer_IDFPool",
        "MolEncoder::MoLFormer_IDFRandomSimplex4View",
        "MolEncoder::MoLFormer_MeanPool",
        "Baseline::TFIDF_SVD_d100",
    }

    raw_rows: list[dict] = []
    panel_probes_store: dict[tuple[str, str], list[pd.DataFrame]] = {}
    panel_sub25_store: dict[tuple[str, str], list[dict]] = {}

    for panel_name, ds_p in targeted_specs:
        cp_panel = cache_dir / f"panel_res__{panel_name}.pkl"
        if cp_panel.exists():
            with open(cp_panel, "rb") as fh:
                cached = pickle.load(fh)
            raw_rows.extend(cached["rows"])
            for k, v in cached["probes"].items():
                panel_probes_store[(panel_name, k)] = v
            for k, v in cached["sub25"].items():
                panel_sub25_store[(panel_name, k)] = v
            logger.info("Loaded cached extended targeted panel [%s] (%d rows)", panel_name, len(cached["rows"]))
            continue

        counts = np.array([len(fc) for fc in ds_p.food_compounds], dtype=np.int64)
        n_nonempty = int((counts > 0).sum())
        pct_nonempty = 100.0 * n_nonempty / float(ds_p.n_foods)
        active_vocab = int((np.asarray(ds_p.presence_csr.sum(axis=0)).ravel() > 0).sum())
        idf_p, _, _ = compute_smooth_idf(ds_p.presence_csr)

        logger.info("Building extended models for panel [%s] (active_vocab=%d, nonempty=%d)...", panel_name, active_vocab, n_nonempty)
        items: list[tuple[str, int, np.ndarray]] = []

        # 6 newly added models/controls
        items.append(("MolEncoder::MoLFormer_IDFPool", 42, _build_panel_mol_idf_pool(ds_p.presence_csr, molf_f32, idf_p)))
        for rs in DEFAULT_SEEDS:
            Q_rand = compute_random_4simplex(ds_p.n_compounds, seed=rs)
            items.append((
                "MolEncoder::MoLFormer_IDFRandomSimplex4View",
                rs,
                _mol_4view_pool_f32(ds_p.presence_csr, molf_f32, Q_rand, idf_full=idf_p),
            ))
        items.append(("BipartiteGraph::LightGCN_2Hop_d100", 42, _build_panel_lightgcn_2hop(ds_p.presence_csr, idf_p, d=100)))
        items.append(("Baseline::Taste_TFIDF_NMF_d75", 42, _build_panel_taste_nmf75(ds_p.presence_csr, idf_p, ds_p.taste_probs)))
        M_cg, _ = build_sparse_4view_block_matrix(ds_p.presence_csr, idf_p, w_soft2)
        items.append((
            "Baseline::CG_Soft2_Taste_TFIDF_SVD_d75",
            42,
            TruncatedSVD(n_components=min(75, M_cg.shape[0] - 1, M_cg.shape[1] - 1), random_state=42).fit_transform(M_cg).astype(np.float32),
        ))
        items.append((
            "MolEncoder::CG_Soft2_MoLFormer_IDFTaste",
            42,
            _mol_4view_pool_f32(ds_p.presence_csr, molf_f32, w_soft2, idf_full=idf_p),
        ))

        # Also evaluate the 3 reference models needed for exact fold-matched & 25-subsample paired stats
        items.append(("MolEncoder::MoLFormer_IDFTastePool", 42, _mol_4view_pool_f32(ds_p.presence_csr, molf_f32, ds_p.taste_probs, idf_full=idf_p)))
        items.append(("MolEncoder::MoLFormer_MeanPool", 42, _mol_mean_pool(ds_p.presence_csr, molf_f32)))
        X_tf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False).fit_transform(ds_p.presence_csr)
        items.append((
            "Baseline::TFIDF_SVD_d100",
            42,
            TruncatedSVD(n_components=min(100, X_tf.shape[0] - 1, X_tf.shape[1] - 1), random_state=42).fit_transform(X_tf).astype(np.float32),
        ))

        p_rows_local: list[dict] = []
        p_probes_local: dict[str, list[pd.DataFrame]] = {}
        p_sub25_local: dict[str, list[dict]] = {}

        with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(items))) as ex:
            futs = [
                ex.submit(
                    _eval_panel_full_worker,
                    panel_name, m_name, s, X_m, ds_p.y_true, ds_p.n_classes,
                    n_nonempty, pct_nonempty, active_vocab,
                    subsamples_25 if m_name in stat_models else None,
                )
                for m_name, s, X_m in items
            ]
            for fut in as_completed(futs):
                sr, pr, sub25 = fut.result()
                p_rows_local.append(sr)
                if sr["model"] in stat_models:
                    p_probes_local.setdefault(sr["model"], []).append(pd.DataFrame(pr))
                    if sub25 is not None:
                        p_sub25_local.setdefault(sr["model"], []).append(sub25)

        with open(cp_panel, "wb") as fh:
            pickle.dump({"rows": p_rows_local, "probes": p_probes_local, "sub25": p_sub25_local}, fh)

        raw_rows.extend(p_rows_local)
        for k, v in p_probes_local.items():
            panel_probes_store[(panel_name, k)] = v
        for k, v in p_sub25_local.items():
            panel_sub25_store[(panel_name, k)] = v
        logger.info("Finished extended targeted panel [%s]", panel_name)

    # Random_M200 (5 subsampling seeds 42..46) for the 6 newly added models
    cp_m200 = cache_dir / "panel_res__Random_M200.pkl"
    if cp_m200.exists():
        with open(cp_m200, "rb") as fh:
            m200_rows = pickle.load(fh)
        logger.info("Loaded cached Random_M200 extended rows (%d)", len(m200_rows))
    else:
        m200_rows = []
        for s_sub in DEFAULT_SEEDS:
            ds_m = build_subsampled_dataset(dataset, max_compounds=200, seed=s_sub)
            counts = np.array([len(fc) for fc in ds_m.food_compounds], dtype=np.int64)
            n_nonempty = int((counts > 0).sum())
            pct_nonempty = 100.0 * n_nonempty / float(ds_m.n_foods)
            active_vocab = int((np.asarray(ds_m.presence_csr.sum(axis=0)).ravel() > 0).sum())
            idf_m, _, _ = compute_smooth_idf(ds_m.presence_csr)

            Q_rand_m = compute_random_4simplex(ds_m.n_compounds, seed=s_sub)
            M_cg_m, _ = build_sparse_4view_block_matrix(ds_m.presence_csr, idf_m, w_soft2)
            items_m = [
                ("MolEncoder::MoLFormer_IDFPool", s_sub, _build_panel_mol_idf_pool(ds_m.presence_csr, molf_f32, idf_m)),
                ("MolEncoder::MoLFormer_IDFRandomSimplex4View", s_sub, _mol_4view_pool_f32(ds_m.presence_csr, molf_f32, Q_rand_m, idf_full=idf_m)),
                ("BipartiteGraph::LightGCN_2Hop_d100", s_sub, _build_panel_lightgcn_2hop(ds_m.presence_csr, idf_m, d=100)),
                ("Baseline::Taste_TFIDF_NMF_d75", s_sub, _build_panel_taste_nmf75(ds_m.presence_csr, idf_m, ds_m.taste_probs, max_iter=300)),
                ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d75", s_sub, TruncatedSVD(n_components=75, random_state=42).fit_transform(M_cg_m).astype(np.float32)),
                ("MolEncoder::CG_Soft2_MoLFormer_IDFTaste", s_sub, _mol_4view_pool_f32(ds_m.presence_csr, molf_f32, w_soft2, idf_full=idf_m)),
            ]
            with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(items_m))) as ex:
                futs = [
                    ex.submit(
                        _eval_panel_full_worker,
                        "Random_M200", m_name, s, X_m, ds_m.y_true, ds_m.n_classes,
                        n_nonempty, pct_nonempty, active_vocab, None,
                    )
                    for m_name, s, X_m in items_m
                ]
                for fut in as_completed(futs):
                    sr, _, _ = fut.result()
                    m200_rows.append(sr)
            logger.info("Finished Random_M200 seed=%d extended models", s_sub)
        with open(cp_m200, "wb") as fh:
            pickle.dump(m200_rows, fh)

    raw_rows.extend(m200_rows)

    # Aggregate multi-seed models per (panel, model) and merge read-only with Option A's targeted_panel_controls.csv
    df_new_agg = (
        pd.DataFrame(raw_rows)
        .groupby(["panel", "model", "metric_note"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            active_vocab=("active_vocab", "mean"),
            n_nonempty_foods=("n_nonempty_foods", "mean"),
            pct_nonempty_foods=("pct_nonempty_foods", "mean"),
            logreg_macro_f1=("logreg_macro_f1", "mean"),
            logreg_weighted_f1=("logreg_weighted_f1", "mean"),
            logreg_top3_acc=("logreg_top3_acc", "mean"),
            knn_k5_macro_f1=("knn_k5_macro_f1", "mean"),
            loo_map=("loo_map", "mean"),
            cluster_k30_ami=("cluster_k30_ami", "mean"),
            cluster_k30_mapped_macro_f1=("cluster_k30_mapped_macro_f1", "mean"),
        )
    )
    df_opt_a_panels = pd.read_csv(OPT_A_DIR / "targeted_panel_controls.csv")
    df_opt_a_panels["n_seeds"] = 1
    df_ext = (
        pd.concat([df_opt_a_panels, df_new_agg], ignore_index=True)
        .drop_duplicates(subset=["panel", "model"], keep="last")
        .sort_values(["panel", "logreg_macro_f1"], ascending=[True, False])
        .reset_index(drop=True)
    )
    df_ext.to_csv(out_extended_csv, index=False)

    # Paired stats (Nadeau-Bengio + Bayesian + 25-subsample clustering diffs) on the 3 targeted panels
    panel_contrasts = (
        ("MolEncoder::MoLFormer_IDFTastePool", "MolEncoder::MoLFormer_IDFPool"),
        ("MolEncoder::MoLFormer_IDFTastePool", "MolEncoder::MoLFormer_IDFRandomSimplex4View"),
        ("MolEncoder::MoLFormer_IDFTastePool", "MolEncoder::MoLFormer_MeanPool"),
        ("MolEncoder::MoLFormer_IDFTastePool", "Baseline::TFIDF_SVD_d100"),
    )

    stat_rows: list[dict] = []
    for panel_name, _ in targeted_specs:
        for m_a, m_b in panel_contrasts:
            df_pa = pd.concat(panel_probes_store[(panel_name, m_a)], ignore_index=True)
            df_pb = pd.concat(panel_probes_store[(panel_name, m_b)], ignore_index=True)

            # 25-subsample AMI & Map-F1 paired diff
            ami_a = np.mean([d["ami"] for d in panel_sub25_store[(panel_name, m_a)]], axis=0)
            ami_b = np.mean([d["ami"] for d in panel_sub25_store[(panel_name, m_b)]], axis=0)
            mf1_a = np.mean([d["mf1"] for d in panel_sub25_store[(panel_name, m_a)]], axis=0)
            mf1_b = np.mean([d["mf1"] for d in panel_sub25_store[(panel_name, m_b)]], axis=0)
            d_ami = ami_a - ami_b
            d_mf1 = mf1_a - mf1_b

            for ptype in ("logreg", "knn_cosine_k5"):
                va = df_pa[df_pa["probe_type"] == ptype].groupby("fold_id")["macro_f1"].mean().sort_index().to_numpy()
                vb = df_pb[df_pb["probe_type"] == ptype].groupby("fold_id")["macro_f1"].mean().sort_index().to_numpy()
                res = nadeau_bengio_and_bayesian_test(va, vb, test_train_ratio=0.5, ropes=(0.01, 0.005))
                r01 = res["bayesian"]["rope_0.010"]
                stat_rows.append(
                    {
                        "panel": panel_name,
                        "probe_type": ptype,
                        "model_A": m_a,
                        "model_B": m_b,
                        "mean_A": res["mean_a"],
                        "mean_B": res["mean_b"],
                        "diff_A_minus_B": res["mean_diff_a_minus_b"],
                        "se_nb": res["se_nb"],
                        "t_nb": res["t_nb"],
                        "p_nb": res["p_nb"],
                        "p_A_gt_B_rope01": r01["p_a_gt_b"],
                        "p_ROPE_rope01": r01["p_rope"],
                        "p_B_gt_A_rope01": r01["p_b_gt_a"],
                        "sub25_ami_A": float(ami_a.mean()),
                        "sub25_ami_B": float(ami_b.mean()),
                        "sub25_ami_diff": float(d_ami.mean()),
                        "sub25_ami_p025": float(np.percentile(d_ami, 2.5)),
                        "sub25_ami_p975": float(np.percentile(d_ami, 97.5)),
                        "sub25_ami_wins_A": int((d_ami > 0.0).sum()),
                        "sub25_mf1_diff": float(d_mf1.mean()),
                        "sub25_mf1_wins_A": int((d_mf1 > 0.0).sum()),
                    }
                )

    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(out_stats_csv, index=False)
    logger.info("Saved extended panels (%d rows) & panel stats (%d rows).", len(df_ext), len(df_stats))
    return df_ext, df_stats


# ---------------------------------------------------------------------------
# Section 5.2 (cont.): OOV Alignment for LightGCN_2Hop_d100 & CG_Soft2_MoLFormer
# ---------------------------------------------------------------------------


def _eval_oov_pair_worker(
    scenario: str,
    holdout_frac: float,
    oov_seed: int,
    model_name: str,
    E_tr: np.ndarray,
    E_te: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    test_nonempty_mask: Optional[np.ndarray],
) -> list[dict]:
    frows = evaluate_asymmetric_probes(
        E_train=E_tr,
        E_test=E_te,
        y_true=y_true,
        n_classes=n_classes,
        test_nonempty_mask=test_nonempty_mask,
        n_splits=3,
        n_repeats=5,
        cv_random_state=42,
    )
    df_f = pd.DataFrame(frows)
    out = []
    for sub_name, grp in df_f.groupby("eval_subset"):
        out.append(
            {
                "scenario": scenario,
                "holdout_frac": float(holdout_frac),
                "oov_seed": int(oov_seed),
                "eval_subset": str(sub_name),
                "model": model_name,
                "logreg_macro_f1": float(grp["logreg_macro_f1"].mean()),
                "logreg_weighted_f1": float(grp["logreg_weighted_f1"].mean()),
                "logreg_top3_acc": float(grp["logreg_top3_acc"].mean()),
                "knn_cosine_k5_macro_f1": float(grp["knn_cosine_k5_macro_f1"].mean()),
            }
        )
    return out


def run_oov_kbs_closing(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    oov_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    holdout_fracs: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    n_workers: int = 6,
    out_csv: Path = KBS_DIR / "oov_kbs_closing.csv",
) -> pd.DataFrame:
    """Evaluate LightGCN_2Hop_d100 & CG_Soft2_MoLFormer_IDFTaste_MedianOOV on Scenario A & B OOV."""
    ensure_kbs_dirs(KBS_DIR)
    V = dataset.n_compounds
    molf_f32 = np.asarray(molformer_emb, dtype=np.float32)
    w_soft2 = compute_confidence_gated_weights(dataset.taste_probs, "soft2")
    X_full = dataset.presence_csr

    tasks = []

    # Scenario A: partial holdout (0, 25, 50, 75%)
    for r in holdout_fracs:
        for s in oov_seeds:
            seen_mask, _ = split_vocabulary_holdout(V, r, seed=s)
            idf_info = compute_seen_only_idf(X_full, seen_mask)
            X_seen = _restrict_presence_to_mask(X_full, seen_mask)

            # 1. LightGCN_2Hop_d100 fitted strictly on V_seen (test unseen compounds have zero edges -> E_te == E_tr)
            X_seen_cols = X_full[:, seen_mask].tocsr()
            idf_seen_cols = idf_info["idf_naive_full"][seen_mask]
            E_lg_seen = _build_panel_lightgcn_2hop(X_seen_cols, idf_seen_cols, d=100)
            tasks.append(("A_partial_holdout", r, s, "BipartiteGraph::LightGCN_2Hop_d100", E_lg_seen, E_lg_seen, None))

            # 2. CG_Soft2_MoLFormer_IDFTaste (MedianOOV fallback)
            E_cg_tr = _mol_4view_pool_f32(X_seen, molf_f32, w_soft2, idf_full=idf_info["idf_naive_full"])
            E_cg_te = _mol_4view_pool_f32(X_full, molf_f32, w_soft2, idf_full=idf_info["idf_median_full"])
            tasks.append(("A_partial_holdout", r, s, "MolEncoder::CG_Soft2_MoLFormer_IDFTaste_MedianOOV", E_cg_tr, E_cg_te, None))

    # Scenario B: 100% disjoint halves (V_A vs V_B)
    for s in oov_seeds:
        mask_a, mask_b = split_vocabulary_disjoint_halves(V, seed=s)
        idf_info = compute_seen_only_idf(X_full, mask_a)
        X_a = _restrict_presence_to_mask(X_full, mask_a)
        X_b = _restrict_presence_to_mask(X_full, mask_b)
        nonempty_b = np.asarray(X_b.sum(axis=1)).ravel() > 0

        # 1. LightGCN_2Hop_d100: fitted on V_A; on disjoint V_B zero overlap -> exact zero embeddings
        X_a_cols = X_full[:, mask_a].tocsr()
        idf_a_cols = idf_info["idf_naive_full"][mask_a]
        E_lg_a = _build_panel_lightgcn_2hop(X_a_cols, idf_a_cols, d=100)
        E_lg_b = np.zeros_like(E_lg_a)
        tasks.append(("B_disjoint_100pct", 1.0, s, "BipartiteGraph::LightGCN_2Hop_d100", E_lg_a, E_lg_b, nonempty_b))

        # 2. CG_Soft2_MoLFormer_IDFTaste (MedianOOV fallback)
        E_cg_a = _mol_4view_pool_f32(X_a, molf_f32, w_soft2, idf_full=idf_info["idf_naive_full"])
        E_cg_b = _mol_4view_pool_f32(X_b, molf_f32, w_soft2, idf_full=idf_info["idf_median_full"])
        tasks.append(("B_disjoint_100pct", 1.0, s, "MolEncoder::CG_Soft2_MoLFormer_IDFTaste_MedianOOV", E_cg_a, E_cg_b, nonempty_b))

    all_rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(tasks))) as ex:
        futs = [
            ex.submit(
                _eval_oov_pair_worker, sc, r, s, mn, Etr, Ete, dataset.y_true, dataset.n_classes, mask_ne
            )
            for sc, r, s, mn, Etr, Ete, mask_ne in tasks
        ]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    df_raw = pd.DataFrame(all_rows)
    df_sum = (
        df_raw.groupby(["scenario", "holdout_frac", "eval_subset", "model"], as_index=False)
        .agg(
            n_seeds=("oov_seed", "nunique"),
            logreg_macro_f1_mean=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1_mean=("logreg_weighted_f1", "mean"),
            logreg_top3_acc_mean=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1_mean=("knn_cosine_k5_macro_f1", "mean"),
            knn_cosine_k5_macro_f1_std=("knn_cosine_k5_macro_f1", "std"),
        )
        .sort_values(["scenario", "holdout_frac", "eval_subset", "logreg_macro_f1_mean"], ascending=[True, True, True, False])
        .reset_index(drop=True)
    )
    df_sum.to_csv(out_csv, index=False)
    df_raw.to_csv(KBS_DIR / "oov_kbs_closing_per_seed.csv", index=False)
    logger.info("Saved KBS Closing OOV summary (%d rows) to %s", len(df_sum), out_csv)
    return df_sum
