"""Option A Block 3: Strictly Inductive 3x10 CV Check & Realistic Shared-Panel Controls.

1. Strictly Inductive 3x10 Stratified CV: fits IDF (with median-IDF fallback for test-only
   compounds), TruncatedSVD, NMF, and PCA strictly inside the 455 training foods per fold,
   then projects the 228 held-out test foods via `.transform()`.
2. Realistic Targeted Metabolomics Panels:
   - SharedPanel_Top200 (fixed global top-200 highest-df compounds)
   - SharedPanel_Top500 (fixed global top-500 highest-df compounds)
   - FreqRanked_PerFood200 (per-food top-200 highest-df compounds)

Strictly isolated under `results/option_a/`. Zero FlavorDB2 label access during representation fitting.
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
from scipy.stats import spearmanr
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import _fit_predict_logreg_fold, _safe_top3_accuracy
from food_embeddings.fingerprints_and_sparse4v import FINAL_REV_DIR, build_sparse_4view_block_matrix
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_CACHE_DIR,
    OPT_A_DIR,
    evaluate_annotation_density_1d_euclidean,
)
from food_embeddings.idf_and_transformer import compute_smooth_idf, fuse_joint_pca, train_mvc_tasteformer_v2
from food_embeddings.ablations_and_controls import PHASE3_DIR, compute_physchem_4simplex, train_mvc_loo
from food_embeddings.oov import (
    _mol_4view_pool,
    _mol_mean_pool,
    _safe_cosine_dist_cross,
    build_masked_idf_taste_topk_tensors,
)
from food_embeddings.ablation_pipeline import _eval_single_model_summary_for_control
from food_embeddings.utils import l2_normalize

logger = logging.getLogger(__name__)

OPT_A_INDUCTIVE_CACHE = OPT_A_CACHE_DIR / "inductive"


# ---------------------------------------------------------------------------
# Section 5.1: Strictly Inductive 3x10 Stratified CV Check
# ---------------------------------------------------------------------------


def compute_inductive_fold_idf(
    presence_csr: sparse.csr_matrix,
    tr_idx: np.ndarray,
) -> np.ndarray:
    """Compute smooth IDF strictly on `presence_csr[tr_idx]` with median-IDF fallback for df_tr==0."""
    X_tr = presence_csr[tr_idx].tocsr()
    N_tr = X_tr.shape[0]
    df_tr = np.asarray(X_tr.sum(axis=0)).ravel().astype(np.float64)
    idf_tr = np.log((float(N_tr) + 1.0) / (df_tr + 1.0)) + 1.0
    seen = df_tr > 0.0
    if np.any(~seen) and np.any(seen):
        med_idf = float(np.median(idf_tr[seen]))
        idf_tr[~seen] = med_idf
    return idf_tr.astype(np.float32)


def fit_transform_inductive_svd_fold(
    presence_csr: sparse.csr_matrix,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    n_components: int = 100,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit TF-IDF + TruncatedSVD strictly on `tr_idx` and transform `val_idx` (zero test leakage)."""
    X_tr = presence_csr[tr_idx].tocsr()
    X_val = presence_csr[val_idx].tocsr()
    idf_tr = compute_inductive_fold_idf(presence_csr, tr_idx)

    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
    X_tr_tf = tfidf.fit_transform(X_tr)
    X_val_tf = tfidf.transform(X_val)

    eff_d = min(n_components, X_tr_tf.shape[0] - 1, X_tr_tf.shape[1] - 1)
    svd = TruncatedSVD(n_components=eff_d, random_state=random_state)
    Z_tr = svd.fit_transform(X_tr_tf).astype(np.float32)
    Z_val = svd.transform(X_val_tf).astype(np.float32)
    return Z_tr, Z_val, svd.components_.copy(), idf_tr


def _eval_inductive_pair(
    Z_tr: np.ndarray,
    Z_val: np.ndarray,
    y_tr: np.ndarray,
    y_val: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    lr_pred, lr_proba = _fit_predict_logreg_fold(Z_tr, y_tr, Z_val, n_classes=n_classes, inner_splits=2)
    D_tr_tr = _safe_cosine_dist_cross(Z_tr, Z_tr)
    D_val_tr = _safe_cosine_dist_cross(Z_val, Z_tr)
    knn = KNeighborsClassifier(n_neighbors=min(5, len(y_tr)), metric="precomputed")
    knn.fit(D_tr_tr, y_tr)
    knn_pred = knn.predict(D_val_tr)
    return {
        "logreg_macro_f1": float(f1_score(y_val, lr_pred, average="macro", zero_division=0)),
        "logreg_weighted_f1": float(f1_score(y_val, lr_pred, average="weighted", zero_division=0)),
        "logreg_top3_acc": _safe_top3_accuracy(y_val, lr_proba, n_classes),
        "knn_cosine_k5_macro_f1": float(f1_score(y_val, knn_pred, average="macro", zero_division=0)),
    }


_IND_CTX: dict = {}


def _init_inductive_worker(
    presence_csr: sparse.csr_matrix,
    y_true: np.ndarray,
    n_classes: int,
    taste_probs: np.ndarray,
    physchem_4: np.ndarray,
    molformer_npy_path: str,
    morgan_npy_path: str,
) -> None:
    """Load shared read-only matrices ONCE per worker using memory-mapped .npy files (zero IPC duplication)."""
    _IND_CTX["presence_csr"] = presence_csr
    _IND_CTX["y_true"] = y_true
    _IND_CTX["n_classes"] = n_classes
    _IND_CTX["taste_probs"] = taste_probs
    _IND_CTX["physchem_4"] = physchem_4
    _IND_CTX["molformer_emb"] = np.load(molformer_npy_path, mmap_mode="r")
    _IND_CTX["morgan_fp"] = np.load(morgan_npy_path, mmap_mode="r")


def _mol_4view_pool_f32(
    presence_csr: sparse.csr_matrix,
    mol_emb_f32: np.ndarray,
    taste_probs: np.ndarray,
    idf_full: np.ndarray,
) -> np.ndarray:
    """Zero-copy float32 4-view IDF*taste pooling (avoids duplicating mmap arrays to float64)."""
    X = presence_csr.astype(np.float32)
    tp = np.asarray(taste_probs, dtype=np.float32)
    idf_32 = np.asarray(idf_full, dtype=np.float32)
    N = X.shape[0]
    d_mol = mol_emb_f32.shape[1]

    blocks = []
    for t in range(4):
        w_t = idf_32 * tp[:, t]
        W_t = X.multiply(w_t).tocsr()
        denom = np.asarray(W_t.sum(axis=1)).ravel().astype(np.float32)
        U_t = np.zeros((N, d_mol), dtype=np.float32)
        pos = denom > 1e-12
        if pos.any():
            U_t[pos] = ((W_t[pos] @ mol_emb_f32) / (denom[pos, None] + np.float32(1e-8))).astype(np.float32)
        blocks.append(l2_normalize(U_t))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def _inductive_fold_worker(
    fold_id: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    cache_path: str,
) -> list[dict]:
    cp = Path(cache_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            return pickle.load(fh)

    presence_csr = _IND_CTX["presence_csr"]
    y_true = _IND_CTX["y_true"]
    n_classes = _IND_CTX["n_classes"]
    taste_probs = _IND_CTX["taste_probs"]
    physchem_4 = _IND_CTX["physchem_4"]
    molformer_emb = _IND_CTX["molformer_emb"]
    morgan_fp = _IND_CTX["morgan_fp"]

    X_tr = presence_csr[tr_idx].tocsr()
    X_val = presence_csr[val_idx].tocsr()
    y_tr = y_true[tr_idx]
    y_val = y_true[val_idx]
    idf_tr = compute_inductive_fold_idf(presence_csr, tr_idx)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. TFIDF_SVD_d100
        Z_tr, Z_val, _, _ = fit_transform_inductive_svd_fold(presence_csr, tr_idx, val_idx, n_components=100, random_state=42)
        rows.append({"fold_id": fold_id, "model_key": "Baseline::TFIDF_SVD_d100", **_eval_inductive_pair(Z_tr, Z_val, y_tr, y_val, n_classes)})

        # 2. TasteWeighted_TFIDF_SVD_d75 (and d100 reused for Fusion)
        M_tr_t, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, taste_probs)
        M_val_t, _ = build_sparse_4view_block_matrix(X_val, idf_tr, taste_probs)
        svd_t75 = TruncatedSVD(n_components=75, random_state=42)
        Z_t75_tr = svd_t75.fit_transform(M_tr_t).astype(np.float32)
        Z_t75_val = svd_t75.transform(M_val_t).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "Baseline::TasteWeighted_TFIDF_SVD_d75", **_eval_inductive_pair(Z_t75_tr, Z_t75_val, y_tr, y_val, n_classes)})

        svd_t100 = TruncatedSVD(n_components=100, random_state=42)
        Z_t100_tr = svd_t100.fit_transform(M_tr_t).astype(np.float32)
        Z_t100_val = svd_t100.transform(M_val_t).astype(np.float32)

        # 3. PhysChem4V_TFIDF_SVD_d100
        M_tr_pc, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, physchem_4)
        M_val_pc, _ = build_sparse_4view_block_matrix(X_val, idf_tr, physchem_4)
        svd_pc = TruncatedSVD(n_components=100, random_state=42)
        Z_pc_tr = svd_pc.fit_transform(M_tr_pc).astype(np.float32)
        Z_pc_val = svd_pc.transform(M_val_pc).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "Baseline::PhysChem4V_TFIDF_SVD_d100", **_eval_inductive_pair(Z_pc_tr, Z_pc_val, y_tr, y_val, n_classes)})

        # 4. TFIDF_NMF_d100
        tf_sub = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
        X_tr_sub = tf_sub.fit_transform(X_tr)
        X_val_sub = tf_sub.transform(X_val)
        nmf = NMF(n_components=100, init="nndsvda", max_iter=500, random_state=42)
        Z_nmf_tr = nmf.fit_transform(X_tr_sub).astype(np.float32)
        Z_nmf_val = nmf.transform(X_val_sub).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "Baseline::TFIDF_NMF_d100", **_eval_inductive_pair(Z_nmf_tr, Z_nmf_val, y_tr, y_val, n_classes)})

        # 5. Morgan_IDFTastePool_PCA100
        E_morg_tr = _mol_4view_pool_f32(X_tr, morgan_fp, taste_probs, idf_full=idf_tr)
        E_morg_val = _mol_4view_pool_f32(X_val, morgan_fp, taste_probs, idf_full=idf_tr)
        pca_morg = PCA(n_components=100, whiten=False, random_state=42)
        Z_morg_tr = pca_morg.fit_transform(l2_normalize(E_morg_tr).astype(np.float64)).astype(np.float32)
        Z_morg_val = pca_morg.transform(l2_normalize(E_morg_val).astype(np.float64)).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "MorganECFP4::Morgan_IDFTastePool_PCA100", **_eval_inductive_pair(Z_morg_tr, Z_morg_val, y_tr, y_val, n_classes)})

        # 6. MoLFormer_IDFTastePool
        E_molf_tr = _mol_4view_pool_f32(X_tr, molformer_emb, taste_probs, idf_full=idf_tr)
        E_molf_val = _mol_4view_pool_f32(X_val, molformer_emb, taste_probs, idf_full=idf_tr)
        rows.append({"fold_id": fold_id, "model_key": "MolEncoder::MoLFormer_IDFTastePool", **_eval_inductive_pair(E_molf_tr, E_molf_val, y_tr, y_val, n_classes)})

        # 7. MoLFormer_IDFTastePool_PCA100
        pca_molf = PCA(n_components=100, whiten=False, random_state=42)
        Z_molf_tr = pca_molf.fit_transform(l2_normalize(E_molf_tr).astype(np.float64)).astype(np.float32)
        Z_molf_val = pca_molf.transform(l2_normalize(E_molf_val).astype(np.float64)).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "MolEncoder::MoLFormer_IDFTastePool_PCA100", **_eval_inductive_pair(Z_molf_tr, Z_molf_val, y_tr, y_val, n_classes)})

        # 8. Fusion_TasteTFIDF100_MoLF_IDFTaste_PCA100 (JointPCA100 fitted strictly on train fold)
        cat_tr = np.concatenate([l2_normalize(Z_t100_tr), l2_normalize(Z_molf_tr)], axis=1).astype(np.float64)
        cat_val = np.concatenate([l2_normalize(Z_t100_val), l2_normalize(Z_molf_val)], axis=1).astype(np.float64)
        pca_j = PCA(n_components=100, whiten=False, random_state=42)
        Z_fus_tr = pca_j.fit_transform(cat_tr).astype(np.float32)
        Z_fus_val = pca_j.transform(cat_val).astype(np.float32)
        rows.append({"fold_id": fold_id, "model_key": "Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", **_eval_inductive_pair(Z_fus_tr, Z_fus_val, y_tr, y_val, n_classes)})

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    tmp.replace(cp)
    return rows


def run_inductive_vs_transductive_cv(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    morgan_fp: np.ndarray,
    n_workers: int = 12,
    cache_dir: Path = OPT_A_INDUCTIVE_CACHE,
    out_csv: Path = OPT_A_DIR / "inductive_vs_transductive_cv.csv",
) -> pd.DataFrame:
    """Run strictly inductive 3x10 CV across 8 anchor models and compare against transductive 3x10 CV."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    Q_physchem = compute_physchem_4simplex(dataset.parent_smiles)
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    splits = list(rskf.split(np.zeros(dataset.n_foods), dataset.y_true))

    # Stage read-only uncompressed .npy files for zero-copy mmap sharing across spawn workers
    molf_mmap_path = cache_dir / "_molformer_mmap.npy"
    morg_mmap_path = cache_dir / "_morgan_mmap.npy"
    if not molf_mmap_path.exists():
        np.save(molf_mmap_path, np.asarray(molformer_emb, dtype=np.float32))
    if not morg_mmap_path.exists():
        np.save(morg_mmap_path, np.asarray(morgan_fp, dtype=np.float32))

    eff_workers = min(max(1, n_workers), 6, len(splits))
    logger.info("Launching strictly inductive 3x10 CV (30 folds) across %d mmap-backed workers...", eff_workers)

    all_rows: list[dict] = []
    with ProcessPoolExecutor(
        max_workers=eff_workers,
        initializer=_init_inductive_worker,
        initargs=(
            dataset.presence_csr,
            dataset.y_true,
            dataset.n_classes,
            dataset.taste_probs,
            Q_physchem,
            str(molf_mmap_path),
            str(morg_mmap_path),
        ),
    ) as ex:
        futs = {}
        for fid, (tr_i, va_i) in enumerate(splits):
            cp = cache_dir / f"inductive_fold{fid:02d}.pkl"
            futs[ex.submit(_inductive_fold_worker, fid, tr_i, va_i, str(cp))] = fid
        done = 0
        for fut in as_completed(futs):
            fid_done = futs[fut]
            all_rows.extend(fut.result())
            done += 1
            logger.info("Inductive CV fold %02d complete (%d / %d folds)", fid_done, done, len(splits))

    df_ind_raw = pd.DataFrame(all_rows)
    df_ind_raw.to_csv(OPT_A_DIR / "inductive_cv_per_fold.csv", index=False)

    df_ind = (
        df_ind_raw.groupby("model_key", as_index=False)
        .agg(
            ind_logreg_f1_mean=("logreg_macro_f1", "mean"),
            ind_logreg_f1_std=("logreg_macro_f1", "std"),
            ind_knn5_f1_mean=("knn_cosine_k5_macro_f1", "mean"),
            ind_knn5_f1_std=("knn_cosine_k5_macro_f1", "std"),
        )
    )

    # Load transductive 30-fold means read-only from Phase 3, Final Revision, and Option A probes
    probe_dfs = []
    for p in (
        PHASE3_DIR / "probes_summary_all.csv",
        FINAL_REV_DIR / "probes_final_rev.csv",
        OPT_A_DIR / "probes_opt_a.csv",
    ):
        if p.exists():
            d = pd.read_csv(p)
            d["model_key"] = d["model_family"].astype(str) + "::" + d["variant"].astype(str)
            probe_dfs.append(d)
    df_trans_all = pd.concat(probe_dfs, ignore_index=True)

    trans_lr = (
        df_trans_all[df_trans_all["probe_type"] == "logreg"]
        .groupby("model_key")["macro_f1"]
        .agg(trans_logreg_f1_mean="mean", trans_logreg_f1_std="std")
        .reset_index()
    )
    trans_knn = (
        df_trans_all[df_trans_all["probe_type"] == "knn_cosine_k5"]
        .groupby("model_key")["macro_f1"]
        .agg(trans_knn5_f1_mean="mean", trans_knn5_f1_std="std")
        .reset_index()
    )

    df_cmp = df_ind.merge(trans_lr, on="model_key", how="left").merge(trans_knn, on="model_key", how="left")
    df_cmp["delta_logreg_ind_minus_trans"] = df_cmp["ind_logreg_f1_mean"] - df_cmp["trans_logreg_f1_mean"]
    df_cmp["delta_knn5_ind_minus_trans"] = df_cmp["ind_knn5_f1_mean"] - df_cmp["trans_knn5_f1_mean"]

    rho_lr, p_lr = spearmanr(df_cmp["ind_logreg_f1_mean"], df_cmp["trans_logreg_f1_mean"])
    rho_knn, p_knn = spearmanr(df_cmp["ind_knn5_f1_mean"], df_cmp["trans_knn5_f1_mean"])
    df_cmp["spearman_rho_logreg"] = float(rho_lr)
    df_cmp["spearman_p_logreg"] = float(p_lr)
    df_cmp["spearman_rho_knn5"] = float(rho_knn)
    df_cmp["spearman_p_knn5"] = float(p_knn)

    df_cmp = df_cmp.sort_values("ind_logreg_f1_mean", ascending=False).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_cmp.to_csv(out_csv, index=False)
    logger.info(
        "Saved inductive vs transductive CV (%d models) | Spearman rho: LogReg=%.4f, kNN5=%.4f",
        len(df_cmp), float(rho_lr), float(rho_knn),
    )
    return df_cmp


# ---------------------------------------------------------------------------
# Section 5.2: Shared-Panel & Frequency-Ranked Targeted Metabolomics Controls
# ---------------------------------------------------------------------------


def build_shared_panel_dataset(dataset: FoodDataset, top_m: int) -> tuple[FoodDataset, np.ndarray]:
    """Globally restrict active vocabulary strictly to the top-M highest-df compounds (unsupervised)."""
    V = dataset.n_compounds
    df_c = np.asarray(dataset.presence_csr.sum(axis=0)).ravel().astype(np.float64)
    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r
    order = np.lexsort((id_rank, -df_c))
    chosen_cols = np.sort(order[: min(top_m, V)])

    keep_mask = np.zeros(V, dtype=bool)
    keep_mask[chosen_cols] = True

    X_sub = dataset.presence_csr.astype(np.float32).multiply(keep_mask.astype(np.float32)).tocsr()
    X_sub.eliminate_zeros()
    fc_sub = [fc[keep_mask[fc]].astype(np.int32) for fc in dataset.food_compounds]

    ds_panel = FoodDataset(
        food_ids=list(dataset.food_ids),
        food_names_raw=list(dataset.food_names_raw),
        categories=list(dataset.categories),
        label_names=list(dataset.label_names),
        y_true=dataset.y_true.copy(),
        compound_ids=list(dataset.compound_ids),
        compound_names=list(dataset.compound_names),
        parent_smiles=list(dataset.parent_smiles),
        taste_probs=dataset.taste_probs.copy(),
        presence_csr=X_sub,
        food_compounds=fc_sub,
    )
    return ds_panel, keep_mask


def build_freq_ranked_per_food_dataset(dataset: FoodDataset, max_compounds: int = 200) -> FoodDataset:
    """Cap every food with |C(f)| > max_compounds by keeping its top-M highest-df compounds."""
    N, V = dataset.n_foods, dataset.n_compounds
    df_c = np.asarray(dataset.presence_csr.sum(axis=0)).ravel().astype(np.float64)
    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r
    order = np.lexsort((id_rank, -df_c))
    global_freq_rank = np.empty(V, dtype=np.int32)
    global_freq_rank[order] = np.arange(V, dtype=np.int32)

    fc_sub: list[np.ndarray] = []
    rows_l, cols_l = [], []
    for i, fc in enumerate(dataset.food_compounds):
        if len(fc) > max_compounds:
            ranks = global_freq_rank[fc]
            part = np.argpartition(ranks, max_compounds)[:max_compounds]
            chosen = np.sort(fc[part]).astype(np.int32)
        else:
            chosen = fc.astype(np.int32, copy=True)
        fc_sub.append(chosen)
        rows_l.append(np.full(len(chosen), i, dtype=np.int32))
        cols_l.append(chosen)

    r_arr = np.concatenate(rows_l)
    c_arr = np.concatenate(cols_l)
    X_sub = sparse.csr_matrix((np.ones(len(r_arr), dtype=np.float32), (r_arr, c_arr)), shape=(N, V), dtype=np.float32)

    return FoodDataset(
        food_ids=list(dataset.food_ids),
        food_names_raw=list(dataset.food_names_raw),
        categories=list(dataset.categories),
        label_names=list(dataset.label_names),
        y_true=dataset.y_true.copy(),
        compound_ids=list(dataset.compound_ids),
        compound_names=list(dataset.compound_names),
        parent_smiles=list(dataset.parent_smiles),
        taste_probs=dataset.taste_probs.copy(),
        presence_csr=X_sub,
        food_compounds=fc_sub,
    )


def _panel_model_worker(
    panel_name: str,
    model_name: str,
    X_m: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    n_nonempty: int,
    pct_nonempty: float,
    active_vocab: int,
) -> dict:
    m = _eval_single_model_summary_for_control(X_m, y_true, n_classes, k_clust=30, n_splits=3, n_repeats=10)
    return {
        "panel": panel_name,
        "model": model_name,
        "active_vocab": int(active_vocab),
        "n_nonempty_foods": int(n_nonempty),
        "pct_nonempty_foods": float(pct_nonempty),
        "logreg_macro_f1": m["logreg_macro_f1"],
        "logreg_weighted_f1": m["logreg_weighted_f1"],
        "logreg_top3_acc": m["logreg_top3_acc"],
        "knn_k5_macro_f1": m["knn_cosine_k5_macro_f1"],
        "loo_map": m["loo_map"],
        "cluster_k30_ami": m["spectral_k30_ami"],
        "cluster_k30_mapped_macro_f1": m["spectral_k30_mapped_macro_f1"],
        "metric_note": "cosine / spectral_cosine",
    }


def run_targeted_panel_controls(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    morgan_fp: np.ndarray,
    epochs: int = 100,
    n_workers: int = 8,
    out_csv: Path = OPT_A_DIR / "targeted_panel_controls.csv",
) -> pd.DataFrame:
    """Run SharedPanel_Top200, SharedPanel_Top500, and FreqRanked_PerFood200 across 8 models."""
    Q_physchem = compute_physchem_4simplex(dataset.parent_smiles)

    ds_p200, mask_200 = build_shared_panel_dataset(dataset, top_m=200)
    ds_p500, mask_500 = build_shared_panel_dataset(dataset, top_m=500)
    ds_freq200 = build_freq_ranked_per_food_dataset(dataset, max_compounds=200)

    panel_specs = [
        ("SharedPanel_Top200", ds_p200, mask_200),
        ("SharedPanel_Top500", ds_p500, mask_500),
        ("FreqRanked_PerFood200", ds_freq200, None),
    ]

    all_rows: list[dict] = []
    for panel_name, ds_p, col_mask in panel_specs:
        counts = np.array([len(fc) for fc in ds_p.food_compounds], dtype=np.int64)
        n_nonempty = int((counts > 0).sum())
        pct_nonempty = 100.0 * n_nonempty / float(ds_p.n_foods)
        active_vocab = int((np.asarray(ds_p.presence_csr.sum(axis=0)).ravel() > 0).sum())
        logger.info(
            "Targeted panel [%s]: active_vocab=%d, nonempty_foods=%d/%d (%.2f%%)",
            panel_name, active_vocab, n_nonempty, ds_p.n_foods, pct_nonempty,
        )

        # 1. AnnotationDensity_1D (well-defined Euclidean metrics!)
        ad = evaluate_annotation_density_1d_euclidean(counts, ds_p.y_true, ds_p.n_classes, k_clust=30)
        all_rows.append(
            {
                "panel": panel_name,
                "model": "Baseline::AnnotationDensity_1D_Euclidean",
                "active_vocab": active_vocab,
                "n_nonempty_foods": n_nonempty,
                "pct_nonempty_foods": pct_nonempty,
                "logreg_macro_f1": ad["logreg_macro_f1"],
                "logreg_weighted_f1": ad["logreg_weighted_f1"],
                "logreg_top3_acc": ad["logreg_top3_acc"],
                "knn_k5_macro_f1": ad["knn_euclidean_k5_macro_f1"],
                "loo_map": ad["loo_euclidean_map"],
                "cluster_k30_ami": ad["agg_ward_k30_ami"],
                "cluster_k30_mapped_macro_f1": ad["agg_ward_k30_mapped_macro_f1"],
                "metric_note": "euclidean / agg_ward",
            }
        )

        idf_p, idf_z_p, _ = compute_smooth_idf(ds_p.presence_csr)

        # 2. TFIDF_SVD_d100
        X_tf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False).fit_transform(ds_p.presence_csr)
        X_svd100 = TruncatedSVD(n_components=min(100, active_vocab - 1, ds_p.n_foods - 1), random_state=42).fit_transform(X_tf).astype(np.float32)

        # 3. TasteWeighted_TFIDF_SVD_d75
        M_tw, _ = build_sparse_4view_block_matrix(ds_p.presence_csr, idf_p, ds_p.taste_probs)
        X_tw75 = TruncatedSVD(n_components=min(75, M_tw.shape[1] - 1, ds_p.n_foods - 1), random_state=42).fit_transform(M_tw).astype(np.float32)

        # 4. PhysChem4V_TFIDF_SVD_d100
        M_pc, _ = build_sparse_4view_block_matrix(ds_p.presence_csr, idf_p, Q_physchem)
        X_pc100 = TruncatedSVD(n_components=min(100, M_pc.shape[1] - 1, ds_p.n_foods - 1), random_state=42).fit_transform(M_pc).astype(np.float32)

        # 5-7. Morgan & MoLFormer pools
        X_morg_idft = _mol_4view_pool(ds_p.presence_csr, morgan_fp, ds_p.taste_probs, idf_full=idf_p)
        X_molf_mean = _mol_mean_pool(ds_p.presence_csr, molformer_emb)
        X_molf_idft = _mol_4view_pool(ds_p.presence_csr, molformer_emb, ds_p.taste_probs, idf_full=idf_p)

        # 8. MVC_TasteFormer_v2_NoGate_d256 (trained cleanly on restricted panel on GPU; guards empty foods)
        v_idx, v_pad = build_masked_idf_taste_topk_tensors(ds_p, idf_p, allowed_mask=col_mask, K=64)
        res_mvc = train_mvc_loo(
            dataset=ds_p,
            mol_embeddings=molformer_emb,
            idf=idf_p,
            idf_z=idf_z_p,
            view_indices=v_idx,
            view_pad_masks=v_pad,
            K=64,
            d_h=64,
            use_idf_input=True,
            use_rank_pe=False,
            pooling_mode="scaled_cosine",
            p_drop=0.20,
            tau=0.1,
            epochs=epochs,
            batch_size=64,
            seed=42,
        )
        X_mvc = res_mvc.embeddings

        items = [
            ("Baseline::TFIDF_SVD_d100", X_svd100),
            ("Baseline::TasteWeighted_TFIDF_SVD_d75", X_tw75),
            ("Baseline::PhysChem4V_TFIDF_SVD_d100", X_pc100),
            ("MorganECFP4::Morgan_IDFTastePool", X_morg_idft),
            ("MolEncoder::MoLFormer_MeanPool", X_molf_mean),
            ("MolEncoder::MoLFormer_IDFTastePool", X_molf_idft),
            ("Transformer::MVC_TasteFormer_v2_NoGate_d256", X_mvc),
        ]

        with ProcessPoolExecutor(max_workers=min(max(1, n_workers), len(items))) as ex:
            futs = [
                ex.submit(
                    _panel_model_worker, panel_name, m_name, X_m,
                    ds_p.y_true, ds_p.n_classes, n_nonempty, pct_nonempty, active_vocab,
                )
                for m_name, X_m in items
            ]
            for fut in as_completed(futs):
                all_rows.append(fut.result())

    df = pd.DataFrame(all_rows).sort_values(["panel", "logreg_macro_f1"], ascending=[True, False]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved targeted panel controls (%d rows) to %s", len(df), out_csv)
    return df
