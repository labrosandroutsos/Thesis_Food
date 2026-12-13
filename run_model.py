#!/usr/bin/env python3
"""Parameterized CLI to Train, Embed, and Validate Food Representation Models.

Enables users to train, evaluate, and validate arbitrary combinations of model
families, compound encoders, taste/non-taste weighting schemes, confidence gates,
dimensionalities, targeted metabolomics panels, and evaluation protocols
(transductive, strictly inductive CV, or 100% disjoint OOV transfer).

Examples:
    # 1. Confidence-gated sparse 4-view Taste SVD (75D)
    python run_model.py --family tfidf_svd --weighting idf_taste --gate soft2 --dim 75

    # 2. Frozen MoLFormer-XL with IDF*Taste pooling + PCA(100)
    python run_model.py --family mol_pool --encoder molformer --weighting idf_taste --dim 100

    # 3. Bipartite LightGCN (2-hop, 100D) under strictly inductive 3x10 CV
    python run_model.py --family bipartite_graph --graph-variant lightgcn --dim 100 --eval-mode inductive

    # 4. Confidence-gated MVC-TasteFormer (256D) on GPU
    python run_model.py --family mvc_transformer --weighting idf_taste --gate hard050 --k-tokens 64 --epochs 100

    # 5. Multimodal Fusion (TasteTFIDF100 + MoLFormer PCA100) on SharedPanel_Top500
    python run_model.py --family fusion --fusion-mode joint_pca --dim 100 --panel shared_top500
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

# Single-threaded BLAS before NumPy/SciPy imports
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.model_selection import RepeatedStratifiedKFold

from food_embeddings.ablations_and_controls import (
    build_subsampled_dataset,
    compute_physchem_4simplex,
    compute_random_4simplex,
)
from food_embeddings.cbow import build_view_sequences, _train_single_view_word2vec
from food_embeddings.confidence_gating import compute_confidence_gated_weights, train_mvc_conf_gated
from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.diagnostics import _partition_size_and_purity_stats, _spectral_cosine_partition
from food_embeddings.encoders import get_chemberta_embeddings, get_molformer_embeddings
from food_embeddings.evaluation import evaluate_probes, evaluate_retrieval
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_CACHE_DIR,
    build_sparse_4view_block_matrix,
    extract_morgan_ecfp4,
)
from food_embeddings.idf_and_transformer import compute_smooth_idf, train_mvc_tasteformer_v2
from food_embeddings.inductive_and_panels import (
    _eval_inductive_pair,
    _mol_4view_pool_f32,
    build_freq_ranked_per_food_dataset,
    build_shared_panel_dataset,
    compute_inductive_fold_idf,
    fit_transform_inductive_svd_fold,
)
from food_embeddings.inductive_extended import (
    fit_transform_inductive_lightgcn_fold,
    train_mvc_inductive_fold,
)
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_CACHE_DIR,
    build_symmetric_norm_bipartite_adj,
    evaluate_annotation_density_1d_euclidean,
    extract_rdkit2d_descriptors,
    train_bipartite_gae,
)
from food_embeddings.oov import (
    _mol_mean_pool,
    _restrict_presence_to_mask,
    compute_seen_only_idf,
    evaluate_asymmetric_probes,
    split_vocabulary_disjoint_halves,
)
from food_embeddings.utils import RESULTS_DIR, ensure_dirs, get_device, l2_normalize, set_global_seed, setup_logging

logger = logging.getLogger("run_model")


def _apply_panel(ds: FoodDataset, panel: str, seed: int) -> FoodDataset:
    if panel == "full":
        return ds
    if panel == "shared_top200":
        ds_p, _ = build_shared_panel_dataset(ds, top_m=200)
        return ds_p
    if panel == "shared_top500":
        ds_p, _ = build_shared_panel_dataset(ds, top_m=500)
        return ds_p
    if panel == "freq_per_food200":
        return build_freq_ranked_per_food_dataset(ds, max_compounds=200)
    if panel == "random_m200":
        return build_subsampled_dataset(ds, max_compounds=200, seed=seed)
    raise ValueError(f"Unsupported panel: {panel!r}")


def _resolve_4view_weights(ds: FoodDataset, weighting: str, gate: str, seed: int) -> np.ndarray:
    if weighting in ("taste", "idf_taste"):
        if gate == "none":
            return ds.taste_probs.astype(np.float32)
        return compute_confidence_gated_weights(ds.taste_probs, gate)
    if weighting == "random4v":
        return compute_random_4simplex(ds.n_compounds, seed=seed).astype(np.float32)
    if weighting == "physchem4v":
        return compute_physchem_4simplex(ds.parent_smiles).astype(np.float32)
    raise ValueError(f"4-view weights requested for weighting={weighting!r}")


def _load_compound_encoder(ds: FoodDataset, encoder: str, workers: int) -> np.ndarray:
    if encoder == "molformer":
        return get_molformer_embeddings(ds, use_cache=True).astype(np.float32)
    if encoder == "chemberta":
        return get_chemberta_embeddings(ds, use_cache=True).astype(np.float32)
    if encoder == "morgan":
        FINAL_REV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        return extract_morgan_ecfp4(
            ds.parent_smiles,
            radius=2,
            fp_size=2048,
            cache_path=FINAL_REV_CACHE_DIR / "morgan_ecfp4_2048.npy",
        ).astype(np.float32)
    if encoder == "rdkit2d":
        OPT_A_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        arr, _ = extract_rdkit2d_descriptors(ds.parent_smiles, n_workers=workers)
        return arr.astype(np.float32)
    raise ValueError(f"Unsupported encoder: {encoder!r}")


def _pool_molecular_matrix(
    presence_csr,
    mol_emb: np.ndarray,
    idf: np.ndarray,
    ds: FoodDataset,
    weighting: str,
    gate: str,
    seed: int,
) -> np.ndarray:
    if weighting == "none":
        return _mol_mean_pool(presence_csr, mol_emb)
    if weighting == "idf":
        X = presence_csr.astype(np.float32)
        W_idf = X.multiply(np.asarray(idf, dtype=np.float32)).tocsr()
        den = np.asarray(W_idf.sum(axis=1)).ravel().astype(np.float32)
        out = np.zeros((X.shape[0], mol_emb.shape[1]), dtype=np.float32)
        pos = den > 1e-12
        if pos.any():
            out[pos] = ((W_idf[pos] @ mol_emb) / den[pos, None]).astype(np.float32)
        return out
    W4 = _resolve_4view_weights(ds, weighting, gate, seed)
    idf_use = idf if weighting in ("idf_taste", "random4v", "physchem4v") else np.ones(ds.n_compounds, dtype=np.float32)
    return _mol_4view_pool_f32(presence_csr, mol_emb, W4, idf_full=idf_use)


def build_transductive_embeddings(ds: FoodDataset, args: argparse.Namespace) -> np.ndarray:
    """Build food embeddings on `ds` according to the requested CLI configuration."""
    idf, idf_z, _ = compute_smooth_idf(ds.presence_csr)
    fam = args.family

    if fam == "density_1d":
        counts = np.array([len(fc) for fc in ds.food_compounds], dtype=np.float32)
        return np.log1p(counts)[:, None]

    if fam == "taste_profile_4d":
        X = ds.presence_csr.astype(np.float64)
        cnt = np.maximum(np.asarray(X.sum(axis=1)).ravel(), 1.0)
        return ((X @ ds.taste_probs.astype(np.float64)) / cnt[:, None]).astype(np.float32)

    if fam == "tfidf_svd":
        if args.weighting in ("none", "idf"):
            mat = TfidfTransformer(norm="l2", use_idf=(args.weighting == "idf"), smooth_idf=True).fit_transform(
                ds.presence_csr
            )
        else:
            W4 = _resolve_4view_weights(ds, args.weighting, args.gate, args.seed)
            mat, _ = build_sparse_4view_block_matrix(ds.presence_csr, idf, W4)
        eff_d = min(args.dim, mat.shape[0] - 1, mat.shape[1] - 1)
        return TruncatedSVD(n_components=eff_d, random_state=args.seed).fit_transform(mat).astype(np.float32)

    if fam == "nmf":
        if args.weighting in ("none", "idf"):
            mat = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True).fit_transform(
                ds.presence_csr
            )
        else:
            W4 = _resolve_4view_weights(ds, args.weighting, args.gate, args.seed)
            mat, _ = build_sparse_4view_block_matrix(ds.presence_csr, idf, W4)
        eff_d = min(args.dim, mat.shape[0] - 1, mat.shape[1] - 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return NMF(n_components=eff_d, init="nndsvda", max_iter=500, random_state=args.seed).fit_transform(
                mat
            ).astype(np.float32)

    if fam == "bipartite_graph":
        A_tilde = build_symmetric_norm_bipartite_adj(ds.presence_csr, idf)
        eff_d = min(args.dim, A_tilde.shape[0] - 1, A_tilde.shape[1] - 1)
        E0 = l2_normalize(TruncatedSVD(n_components=eff_d, random_state=args.seed).fit_transform(A_tilde).astype(np.float32))
        if args.graph_variant == "norm_svd":
            return E0
        if args.graph_variant == "lightgcn":
            E_c1 = (A_tilde.T @ E0.astype(np.float64)).astype(np.float64)
            E_f2 = (A_tilde @ E_c1).astype(np.float32)
            return l2_normalize(0.5 * E0 + 0.5 * l2_normalize(E_f2)).astype(np.float32)
        if args.graph_variant == "gae":
            mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)
            emb, _ = train_bipartite_gae(
                A_tilde=A_tilde,
                presence_csr=ds.presence_csr,
                food_init_feat=E0,
                comp_init_feat=mol_emb,
                d_h=args.dim,
                epochs=args.epochs,
                seed=args.seed,
            )
            return emb
        raise ValueError(f"Unsupported graph_variant: {args.graph_variant!r}")

    if fam == "mol_pool":
        mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)
        U = _pool_molecular_matrix(ds.presence_csr, mol_emb, idf, ds, args.weighting, args.gate, args.seed)
        if args.dim and args.dim > 0 and args.dim < U.shape[1]:
            U_l2 = l2_normalize(U).astype(np.float64)
            eff_d = min(args.dim, U_l2.shape[0] - 1, U_l2.shape[1])
            return PCA(n_components=eff_d, whiten=False, random_state=args.seed).fit_transform(U_l2).astype(np.float32)
        return U

    if fam == "mvc_transformer":
        mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)
        d_h = max(8, args.dim // 4)
        if args.gate != "none" or args.weighting in ("random4v", "physchem4v"):
            W4 = _resolve_4view_weights(ds, args.weighting if args.weighting != "none" else "idf_taste", args.gate, args.seed)
            res = train_mvc_conf_gated(
                dataset=ds,
                mol_embeddings=mol_emb,
                idf=idf,
                idf_z=idf_z,
                weights_4=W4,
                require_positive_weight=(args.gate == "hard050"),
                K=args.k_tokens,
                d_h=d_h,
                epochs=args.epochs,
                seed=args.seed,
            )
        else:
            res = train_mvc_tasteformer_v2(
                dataset=ds,
                mol_embeddings=mol_emb,
                idf=idf,
                idf_z=idf_z,
                K=args.k_tokens,
                d_h=d_h,
                use_gate=args.use_residual_gate,
                epochs=args.epochs,
                seed=args.seed,
            )
        return res.embeddings

    if fam == "cbow":
        d_view = max(10, args.dim // 4)
        views = build_view_sequences(ds, ordering=args.cbow_ordering, seed=args.seed)
        counts = np.asarray(ds.presence_csr.sum(axis=1)).ravel().astype(np.float32)
        blocks = []
        pool_idx = {"sum": 0, "mean": 1, "taste_weighted": 2}[args.cbow_pooling]
        for t in range(4):
            res_t = _train_single_view_word2vec(
                sentences=views[t],
                comp_ids=ds.compound_ids,
                presence_csr=ds.presence_csr,
                p_t=ds.taste_probs[:, t],
                counts=counts,
                d=d_view,
                window=args.cbow_window,
                epochs=args.epochs,
                negative=10,
                view_seed=args.seed + 100 * t,
            )
            blocks.append(res_t[pool_idx])
        return np.concatenate(blocks, axis=1).astype(np.float32)

    if fam == "fusion":
        mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)
        W4 = _resolve_4view_weights(ds, args.weighting if args.weighting != "none" else "idf_taste", args.gate, args.seed)
        M_sp, _ = build_sparse_4view_block_matrix(ds.presence_csr, idf, W4)
        eff_sp = min(100, M_sp.shape[0] - 1, M_sp.shape[1] - 1)
        Z_sp = TruncatedSVD(n_components=eff_sp, random_state=args.seed).fit_transform(M_sp).astype(np.float32)

        U_mol = _mol_4view_pool_f32(ds.presence_csr, mol_emb, W4, idf_full=idf)
        eff_m = min(100, ds.n_foods - 1, U_mol.shape[1])
        Z_mol = PCA(n_components=eff_m, whiten=False, random_state=args.seed).fit_transform(
            l2_normalize(U_mol).astype(np.float64)
        ).astype(np.float32)

        cat = np.concatenate([l2_normalize(Z_sp), l2_normalize(Z_mol)], axis=1).astype(np.float32)
        if args.fusion_mode == "concat":
            return cat
        eff_j = min(args.dim, cat.shape[0] - 1, cat.shape[1])
        return PCA(n_components=eff_j, whiten=False, random_state=args.seed).fit_transform(
            cat.astype(np.float64)
        ).astype(np.float32)

    raise ValueError(f"Unsupported family: {fam!r}")


def evaluate_transductive(X: np.ndarray, ds: FoodDataset, args: argparse.Namespace, run_name: str) -> dict:
    if args.family == "density_1d":
        counts = np.array([len(fc) for fc in ds.food_compounds], dtype=np.int64)
        return evaluate_annotation_density_1d_euclidean(counts, ds.y_true, ds.n_classes, k_clust=30)

    p_rows = evaluate_probes(
        X, ds.y_true, args.family, run_name, args.seed, ds.n_classes,
        n_splits=3, n_repeats=10, cv_random_state=42,
    )
    df_p = pd.DataFrame(p_rows)
    lr = df_p[df_p["probe_type"] == "logreg"]
    knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]
    ret = evaluate_retrieval(X, ds.y_true)
    yp30 = _spectral_cosine_partition(X, k=30)
    c30 = _partition_size_and_purity_stats(ds.y_true, yp30, ds.n_classes)

    return {
        "eval_mode": "transductive",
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
        "cluster_entropy_H_C": float(c30["cluster_entropy_H_C"]),
    }


def evaluate_inductive_cv(ds: FoodDataset, args: argparse.Namespace) -> dict:
    """Strictly leak-free inductive CV: fits IDF, SVD/LightGCN/PCA/MVC strictly inside train folds."""
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    splits = list(rskf.split(np.zeros(ds.n_foods), ds.y_true))[: args.n_folds]

    mol_emb = None
    if args.family in ("mol_pool", "mvc_transformer", "fusion"):
        mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)

    fold_rows = []
    for fid, (tr_i, va_i) in enumerate(splits):
        X_tr = ds.presence_csr[tr_i].tocsr()
        X_val = ds.presence_csr[va_i].tocsr()
        idf_tr = compute_inductive_fold_idf(ds.presence_csr, tr_i)

        if args.family == "tfidf_svd":
            if args.weighting in ("none", "idf"):
                Z_tr, Z_val, _, _ = fit_transform_inductive_svd_fold(
                    ds.presence_csr, tr_i, va_i, n_components=args.dim, random_state=args.seed
                )
            else:
                W4 = _resolve_4view_weights(ds, args.weighting, args.gate, args.seed)
                M_tr, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, W4)
                M_val, _ = build_sparse_4view_block_matrix(X_val, idf_tr, W4)
                svd = TruncatedSVD(n_components=min(args.dim, M_tr.shape[0] - 1), random_state=args.seed)
                Z_tr = svd.fit_transform(M_tr).astype(np.float32)
                Z_val = svd.transform(M_val).astype(np.float32)
        elif args.family == "bipartite_graph" and args.graph_variant == "lightgcn":
            Z_tr, Z_val, _, _ = fit_transform_inductive_lightgcn_fold(
                ds.presence_csr, tr_i, va_i, n_components=args.dim, random_state=args.seed
            )
        elif args.family == "mol_pool":
            assert mol_emb is not None
            U_tr = _pool_molecular_matrix(X_tr, mol_emb, idf_tr, ds, args.weighting, args.gate, args.seed)
            U_val = _pool_molecular_matrix(X_val, mol_emb, idf_tr, ds, args.weighting, args.gate, args.seed)
            if args.dim and args.dim > 0 and args.dim < U_tr.shape[1]:
                pca = PCA(n_components=min(args.dim, U_tr.shape[0] - 1, U_tr.shape[1]), random_state=args.seed)
                Z_tr = pca.fit_transform(l2_normalize(U_tr).astype(np.float64)).astype(np.float32)
                Z_val = pca.transform(l2_normalize(U_val).astype(np.float64)).astype(np.float32)
            else:
                Z_tr, Z_val = U_tr, U_val
        elif args.family == "mvc_transformer":
            assert mol_emb is not None
            Z_tr, Z_val, _ = train_mvc_inductive_fold(
                ds, mol_emb, tr_i, va_i, K=args.k_tokens, d_h=max(8, args.dim // 4),
                epochs=args.epochs, seed=args.seed,
            )
        elif args.family == "fusion":
            assert mol_emb is not None
            W4 = _resolve_4view_weights(ds, args.weighting if args.weighting != "none" else "idf_taste", args.gate, args.seed)
            M_tr, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, W4)
            M_val, _ = build_sparse_4view_block_matrix(X_val, idf_tr, W4)
            svd = TruncatedSVD(n_components=100, random_state=args.seed)
            Z_sp_tr = svd.fit_transform(M_tr).astype(np.float32)
            Z_sp_val = svd.transform(M_val).astype(np.float32)
            U_m_tr = _mol_4view_pool_f32(X_tr, mol_emb, W4, idf_full=idf_tr)
            U_m_val = _mol_4view_pool_f32(X_val, mol_emb, W4, idf_full=idf_tr)
            pca_m = PCA(n_components=100, random_state=args.seed)
            Z_m_tr = pca_m.fit_transform(l2_normalize(U_m_tr).astype(np.float64)).astype(np.float32)
            Z_m_val = pca_m.transform(l2_normalize(U_m_val).astype(np.float64)).astype(np.float32)
            C_tr = np.concatenate([l2_normalize(Z_sp_tr), l2_normalize(Z_m_tr)], axis=1).astype(np.float32)
            C_val = np.concatenate([l2_normalize(Z_sp_val), l2_normalize(Z_m_val)], axis=1).astype(np.float32)
            if args.fusion_mode == "concat":
                Z_tr, Z_val = C_tr, C_val
            else:
                pca_j = PCA(n_components=min(args.dim, C_tr.shape[0] - 1, C_tr.shape[1]), random_state=args.seed)
                Z_tr = pca_j.fit_transform(C_tr.astype(np.float64)).astype(np.float32)
                Z_val = pca_j.transform(C_val.astype(np.float64)).astype(np.float32)
        else:
            raise ValueError(f"Inductive CV mode not supported for family={args.family!r} / graph_variant={args.graph_variant!r}")

        fold_rows.append(_eval_inductive_pair(Z_tr, Z_val, ds.y_true[tr_i], ds.y_true[va_i], ds.n_classes))

    df_f = pd.DataFrame(fold_rows)
    return {
        "eval_mode": "inductive",
        "n_folds": int(len(splits)),
        "logreg_macro_f1": float(df_f["logreg_macro_f1"].mean()),
        "logreg_macro_f1_std": float(df_f["logreg_macro_f1"].std(ddof=1)) if len(df_f) > 1 else 0.0,
        "logreg_weighted_f1": float(df_f["logreg_weighted_f1"].mean()),
        "logreg_top3_acc": float(df_f["logreg_top3_acc"].mean()),
        "knn_cosine_k5_macro_f1": float(df_f["knn_cosine_k5_macro_f1"].mean()),
    }


def evaluate_oov_disjoint(ds: FoodDataset, args: argparse.Namespace) -> dict:
    """Scenario B 100% disjoint vocabulary transfer (V_A train compounds -> V_B test compounds)."""
    mask_a, mask_b = split_vocabulary_disjoint_halves(ds.n_compounds, seed=args.seed)
    idf_info = compute_seen_only_idf(ds.presence_csr, mask_a)
    X_a = _restrict_presence_to_mask(ds.presence_csr, mask_a)
    X_b = _restrict_presence_to_mask(ds.presence_csr, mask_b)
    nonempty_b = np.asarray(X_b.sum(axis=1)).ravel() > 0

    if args.family == "mol_pool":
        mol_emb = _load_compound_encoder(ds, args.encoder, args.workers)
        E_a = _pool_molecular_matrix(X_a, mol_emb, idf_info["idf_naive_full"], ds, args.weighting, args.gate, args.seed)
        E_b = _pool_molecular_matrix(X_b, mol_emb, idf_info["idf_median_full"], ds, args.weighting, args.gate, args.seed)
        if args.dim and args.dim > 0 and args.dim < E_a.shape[1]:
            pca = PCA(n_components=min(args.dim, E_a.shape[0] - 1, E_a.shape[1]), random_state=args.seed)
            E_a = pca.fit_transform(l2_normalize(E_a).astype(np.float64)).astype(np.float32)
            E_b = pca.transform(l2_normalize(E_b).astype(np.float64)).astype(np.float32)
    elif args.family == "tfidf_svd":
        X_a_cols = ds.presence_csr[:, mask_a]
        tf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True).fit_transform(X_a_cols)
        E_a = TruncatedSVD(n_components=min(args.dim, tf.shape[0] - 1), random_state=args.seed).fit_transform(tf).astype(np.float32)
        E_b = np.zeros_like(E_a)
    else:
        raise ValueError(f"OOV disjoint quick-eval supports mol_pool or tfidf_svd; got {args.family!r}")

    frows = evaluate_asymmetric_probes(
        E_a, E_b, ds.y_true, ds.n_classes, test_nonempty_mask=nonempty_b, n_splits=3, n_repeats=5, cv_random_state=42
    )
    df_f = pd.DataFrame(frows)
    sub_ne = df_f[df_f["eval_subset"] == "nonempty_test"]
    return {
        "eval_mode": "oov_disjoint",
        "oov_seed": int(args.seed),
        "n_nonempty_test_foods": int(nonempty_b.sum()),
        "logreg_macro_f1": float(sub_ne["logreg_macro_f1"].mean()),
        "logreg_weighted_f1": float(sub_ne["logreg_weighted_f1"].mean()),
        "logreg_top3_acc": float(sub_ne["logreg_top3_acc"].mean()),
        "knn_cosine_k5_macro_f1": float(sub_ne["knn_cosine_k5_macro_f1"].mean()),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train, embed, and validate any Food Representation model configuration.")
    p.add_argument(
        "--family",
        required=True,
        choices=[
            "tfidf_svd",
            "nmf",
            "bipartite_graph",
            "mol_pool",
            "mvc_transformer",
            "cbow",
            "fusion",
            "density_1d",
            "taste_profile_4d",
        ],
        help="Model family to train and evaluate.",
    )
    p.add_argument(
        "--encoder",
        default="molformer",
        choices=["molformer", "chemberta", "morgan", "rdkit2d"],
        help="Frozen compound encoder (used by mol_pool, mvc_transformer, bipartite_graph gae, fusion).",
    )
    p.add_argument(
        "--graph-variant",
        default="lightgcn",
        choices=["norm_svd", "lightgcn", "gae"],
        help="Bipartite graph variant (used when --family bipartite_graph).",
    )
    p.add_argument(
        "--weighting",
        default="idf_taste",
        choices=["none", "idf", "taste", "idf_taste", "random4v", "physchem4v"],
        help="Compound/view weighting scheme (default: idf_taste).",
    )
    p.add_argument(
        "--gate",
        default="none",
        choices=["none", "soft1", "soft2", "ent", "hard050"],
        help="Applicability-domain confidence gate on taste weights (default: none).",
    )
    p.add_argument("--dim", type=int, default=100, help="Target embedding/SVD/PCA/NMF dimension (0 = no PCA for mol_pool).")
    p.add_argument("--k-tokens", type=int, default=64, help="Top-K compounds per view for mvc_transformer (default: 64).")
    p.add_argument("--use-residual-gate", action="store_true", help="Enable residual sigmoid context gate in MVC-TasteFormer.")
    p.add_argument("--fusion-mode", default="joint_pca", choices=["joint_pca", "concat"], help="Fusion combination mode.")
    p.add_argument("--cbow-ordering", default="taste_ranked", choices=["taste_ranked", "fixed_order", "random_order"])
    p.add_argument("--cbow-window", type=int, default=7)
    p.add_argument("--cbow-pooling", default="taste_weighted", choices=["sum", "mean", "taste_weighted"])
    p.add_argument(
        "--panel",
        default="full",
        choices=["full", "shared_top200", "shared_top500", "freq_per_food200", "random_m200"],
        help="Compound panel restriction (default: full 55,747-compound catalog).",
    )
    p.add_argument(
        "--eval-mode",
        default="transductive",
        choices=["transductive", "inductive", "oov_disjoint"],
        help="Evaluation protocol (default: transductive).",
    )
    p.add_argument("--n-folds", type=int, default=30, help="Number of folds to evaluate in inductive CV (max 30).")
    p.add_argument("--epochs", type=int, default=100, help="Training epochs for neural/CBOW models (default: 100).")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--workers", type=int, default=6, help="CPU workers for descriptor extraction (default: 6).")
    p.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: results/custom_runs/<run_name>).")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    setup_logging()
    set_global_seed(args.seed)

    run_name = (
        f"{args.family}_{args.weighting}_gate-{args.gate}_d{args.dim}"
        f"_{args.panel}_{args.eval_mode}_seed{args.seed}"
    )
    out_dir = args.output_dir or (RESULTS_DIR / "custom_runs" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds_full = load_dataset()
    ds = _apply_panel(ds_full, args.panel, seed=args.seed)
    logger.info("Running [%s] on panel=%s (N=%d foods, active_vocab=%d)", run_name, args.panel, ds.n_foods, int((np.asarray(ds.presence_csr.sum(axis=0)).ravel() > 0).sum()))

    if args.eval_mode == "transductive":
        X = build_transductive_embeddings(ds, args)
        np.savez_compressed(
            out_dir / "embeddings.npz",
            embeddings=X.astype(np.float32),
            food_ids=np.asarray(ds.food_ids, dtype=object),
        )
        metrics = evaluate_transductive(X, ds, args, run_name)
    elif args.eval_mode == "inductive":
        metrics = evaluate_inductive_cv(ds, args)
    else:
        metrics = evaluate_oov_disjoint(ds, args)

    metrics["run_name"] = run_name
    metrics["elapsed_s"] = float(time.perf_counter() - t0)
    metrics["config"] = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    flat = {k: v for k, v in metrics.items() if k != "config"}
    pd.DataFrame([flat]).to_csv(out_dir / "metrics.csv", index=False)

    logger.info(
        "Completed [%s] in %.1fs | LogReg=%.4f | kNN5=%.4f | AMI=%s -> %s",
        run_name,
        metrics["elapsed_s"],
        metrics.get("logreg_macro_f1", float("nan")),
        metrics.get("knn_cosine_k5_macro_f1", metrics.get("knn_euclidean_k5_macro_f1", float("nan"))),
        f"{metrics['spectral_k30_ami']:.4f}" if "spectral_k30_ami" in metrics else "n/a",
        out_dir,
    )
    return metrics


if __name__ == "__main__":
    main(sys.argv[1:])
