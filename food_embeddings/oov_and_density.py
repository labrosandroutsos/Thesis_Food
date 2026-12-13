"""Final Revision Block 1.3 & 1.4: Extended OOV Stress Test, Scenario A Symmetric Control,
and Extended Upper-Capped Density Control (M = 200).

Strictly isolated under `results/final_revision/`. Reuses Phase 3 OOV MVC caches and
Phase 3 density/OOV summaries strictly read-only.
"""

from __future__ import annotations

import logging
import os
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import _fit_predict_logreg_fold, _safe_top3_accuracy
from food_embeddings.fingerprints_and_sparse4v import FINAL_REV_DIR, build_sparse_4view_block_matrix
from food_embeddings.idf_and_transformer import compute_smooth_idf, fuse_joint_pca
from food_embeddings.ablations_and_controls import (
    PHASE3_DIR,
    build_subsampled_dataset,
    compute_random_4simplex,
)
from food_embeddings.oov import (
    PHASE3_OOV_CACHE_DIR,
    _mol_4view_pool,
    _mol_mean_pool,
    _restrict_presence_to_mask,
    _safe_cosine_dist_cross,
    compute_seen_only_idf,
    evaluate_asymmetric_probes,
    split_vocabulary_disjoint_halves,
    split_vocabulary_holdout,
)
from food_embeddings.ablation_pipeline import _eval_single_model_summary_for_control
from food_embeddings.utils import DEFAULT_SEEDS, l2_normalize

logger = logging.getLogger(__name__)

FINAL_REV_OOV_CACHE = FINAL_REV_DIR / "cache" / "oov"
FINAL_REV_DENSITY_CACHE = FINAL_REV_DIR / "cache" / "density"


def _fit_taste_tfidf_svd_seen(
    presence_csr: sparse.csr_matrix,
    seen_mask: np.ndarray,
    idf_seen_full: np.ndarray,
    taste_probs: np.ndarray,
    n_components: int = 75,
) -> np.ndarray:
    """Fit TasteWeighted_TFIDF_SVD strictly on `seen_mask` columns (zero OOV access)."""
    X_seen_cols = presence_csr[:, seen_mask].astype(np.float64)
    idf_s = np.asarray(idf_seen_full[seen_mask], dtype=np.float64)
    tp_s = np.asarray(taste_probs[seen_mask], dtype=np.float64)
    M_stacked, _ = build_sparse_4view_block_matrix(X_seen_cols, idf_s, tp_s)
    eff_d = min(n_components, M_stacked.shape[0] - 1, M_stacked.shape[1] - 1)
    svd = TruncatedSVD(n_components=eff_d, random_state=42)
    return svd.fit_transform(M_stacked).astype(np.float32)


def _fit_transform_oov_fusion(
    Z_taste_tr: np.ndarray,
    Z_taste_te: np.ndarray,
    E_molf_idft_tr: np.ndarray,
    E_molf_idft_te: np.ndarray,
    n_pca: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit PCA(100) on MoLFormer seen embeddings and JointPCA(100) on seen concat; project test via .transform()."""
    X_m_tr_l2 = l2_normalize(E_molf_idft_tr).astype(np.float64)
    X_m_te_l2 = l2_normalize(E_molf_idft_te).astype(np.float64)

    eff_m = min(n_pca, X_m_tr_l2.shape[0] - 1, X_m_tr_l2.shape[1])
    pca_molf = PCA(n_components=eff_m, whiten=False, random_state=42)
    Z_m_tr = pca_molf.fit_transform(X_m_tr_l2).astype(np.float32)
    Z_m_te = pca_molf.transform(X_m_te_l2).astype(np.float32)

    # Row-wise L2 normalize each block before joint concatenation
    cat_tr = np.concatenate([l2_normalize(Z_taste_tr), l2_normalize(Z_m_tr)], axis=1).astype(np.float64)
    cat_te = np.concatenate([l2_normalize(Z_taste_te), l2_normalize(Z_m_te)], axis=1).astype(np.float64)

    eff_j = min(n_pca, cat_tr.shape[0] - 1, cat_tr.shape[1])
    pca_joint = PCA(n_components=eff_j, whiten=False, random_state=42)
    Z_j_tr = pca_joint.fit_transform(cat_tr).astype(np.float32)
    Z_j_te = pca_joint.transform(cat_te).astype(np.float32)
    return Z_j_tr, Z_j_te


def build_symmetric_seen_only_embeddings(
    presence_csr: sparse.csr_matrix,
    seen_mask: np.ndarray,
    taste_probs: np.ndarray,
    molformer_emb: np.ndarray,
    morgan_fp: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build strictly V_seen-only food embeddings for symmetric Scenario A control (ZERO OOV column access).

    Every matrix is computed strictly from `presence_csr[:, seen_mask]`, guaranteeing zero
    leakage from any compound in `~seen_mask`.
    """
    seen_mask = np.asarray(seen_mask, dtype=bool)
    X_seen_cols = presence_csr[:, seen_mask].astype(np.float64).tocsr()
    tp_seen = np.asarray(taste_probs[seen_mask], dtype=np.float64)
    molf_seen = np.asarray(molformer_emb[seen_mask], dtype=np.float64)
    morg_seen = np.asarray(morgan_fp[seen_mask], dtype=np.float64)

    idf_info = compute_seen_only_idf(presence_csr, seen_mask)
    idf_seen_only = idf_info["idf_naive_full"][seen_mask]

    # 1. TFIDF_SVD_d100
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
    X_tfidf = tfidf.fit_transform(X_seen_cols)
    eff_d = min(100, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
    Z_tfidf = TruncatedSVD(n_components=eff_d, random_state=42).fit_transform(X_tfidf).astype(np.float32)

    # 2-5. Molecular pools strictly over seen slice
    E_molf_mean = _mol_mean_pool(X_seen_cols, molf_seen)
    E_molf_tw = _mol_4view_pool(X_seen_cols, molf_seen, tp_seen, idf_full=None)
    E_molf_idft = _mol_4view_pool(X_seen_cols, molf_seen, tp_seen, idf_full=idf_seen_only)
    E_morg_tw = _mol_4view_pool(X_seen_cols, morg_seen, tp_seen, idf_full=None)

    return {
        "TFIDF_SVD_d100": Z_tfidf,
        "MoLFormer_MeanPool": E_molf_mean,
        "MoLFormer_TasteWeightedPool": E_molf_tw,
        "MoLFormer_IDFTastePool": E_molf_idft,
        "Morgan_TasteWeightedPool": E_morg_tw,
    }


def _evaluate_symmetric_fold_probes(
    E: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    seen_counts: np.ndarray,
    n_splits: int = 3,
    n_repeats: int = 5,
    cv_random_state: int = 42,
) -> list[dict]:
    """Run RepeatedStratifiedKFold(3, 5) with E_train = E_test = E (strictly V_seen) logging exact empty counts."""
    y_true = np.asarray(y_true, dtype=np.int64)
    seen_counts = np.asarray(seen_counts, dtype=np.int64)
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=cv_random_state
    )
    D_cos = _safe_cosine_dist_cross(E, E)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_id, (tr_idx, val_idx) in enumerate(rskf.split(E, y_true)):
            y_tr = y_true[tr_idx]
            y_val = y_true[val_idx]

            lr_pred, lr_proba = _fit_predict_logreg_fold(
                E[tr_idx], y_tr, E[val_idx], n_classes=n_classes, inner_splits=2
            )
            knn = KNeighborsClassifier(n_neighbors=min(5, len(tr_idx)), metric="precomputed")
            knn.fit(D_cos[np.ix_(tr_idx, tr_idx)], y_tr)
            knn_pred = knn.predict(D_cos[np.ix_(val_idx, tr_idx)])

            n_empty_tr = int((seen_counts[tr_idx] == 0).sum())
            n_empty_te = int((seen_counts[val_idx] == 0).sum())
            n_nonempty_te = int((seen_counts[val_idx] > 0).sum())

            rows.append(
                {
                    "fold_id": int(fold_id),
                    "n_empty_train_foods": n_empty_tr,
                    "n_empty_test_foods": n_empty_te,
                    "n_nonempty_test_foods": n_nonempty_te,
                    "logreg_macro_f1": float(f1_score(y_val, lr_pred, average="macro", zero_division=0)),
                    "logreg_weighted_f1": float(f1_score(y_val, lr_pred, average="weighted", zero_division=0)),
                    "logreg_top3_acc": _safe_top3_accuracy(y_val, lr_proba, n_classes),
                    "knn_cosine_k5_macro_f1": float(f1_score(y_val, knn_pred, average="macro", zero_division=0)),
                }
            )
    return rows


def _oov_ext_worker(
    model_name: str,
    E_tr: np.ndarray,
    E_te: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    test_nonempty_mask: Optional[np.ndarray],
    n_splits: int,
    n_repeats: int,
    meta_fields: dict,
    part_file: Optional[str] = None,
) -> list[dict]:
    if part_file is not None and Path(part_file).exists():
        return pd.read_csv(part_file).to_dict(orient="records")
    fold_rows = evaluate_asymmetric_probes(
        E_train=E_tr,
        E_test=E_te,
        y_true=y_true,
        n_classes=n_classes,
        test_nonempty_mask=test_nonempty_mask,
        n_splits=n_splits,
        n_repeats=n_repeats,
        cv_random_state=42,
    )
    for fr in fold_rows:
        fr.update(meta_fields)
        fr["model"] = model_name
    if part_file is not None:
        pf = Path(part_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(".tmp")
        pd.DataFrame(fold_rows).to_csv(tmp, index=False)
        tmp.replace(pf)
    return fold_rows


def _oov_sym_worker(
    model_name: str,
    E: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    seen_counts: np.ndarray,
    n_splits: int,
    n_repeats: int,
    meta_fields: dict,
    part_file: Optional[str] = None,
) -> list[dict]:
    if part_file is not None and Path(part_file).exists():
        return pd.read_csv(part_file).to_dict(orient="records")
    fold_rows = _evaluate_symmetric_fold_probes(
        E=E,
        y_true=y_true,
        n_classes=n_classes,
        seen_counts=seen_counts,
        n_splits=n_splits,
        n_repeats=n_repeats,
        cv_random_state=42,
    )
    for fr in fold_rows:
        fr.update(meta_fields)
        fr["model"] = model_name
    if part_file is not None:
        pf = Path(part_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(".tmp")
        pd.DataFrame(fold_rows).to_csv(tmp, index=False)
        tmp.replace(pf)
    return fold_rows


def run_extended_oov_and_symmetric_diagnostic(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    morgan_fp: np.ndarray,
    oov_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    holdout_fracs: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    n_splits: int = 3,
    n_repeats: int = 5,
    n_workers: int = 14,
    cache_dir: Path = FINAL_REV_OOV_CACHE,
    out_ext_summary: Path = FINAL_REV_DIR / "oov_extended_summary.csv",
    out_sym_summary: Path = FINAL_REV_DIR / "oov_symmetric_diagnostic.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the 8 new OOV models (Scenarios A & B) + Scenario A symmetric diagnostic (6 models).

    Uses a single persistent bounded ProcessPoolExecutor with per-model checkpointing so all CPU
    workers remain saturated with zero per-block barrier idle time and bounded RAM.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    N, V = dataset.n_foods, dataset.n_compounds
    X_full = dataset.presence_csr.astype(np.float64)

    ext_rows: list[dict] = []
    sym_rows: list[dict] = []

    max_inflight = max(2, n_workers + 4)

    def _submit_bounded(ex, pending: set, fn, *fn_args, target_rows: list[dict], done_counter: list[int], label: str):
        while len(pending) >= max_inflight:
            done_set, pending_rem = wait(pending, return_when=FIRST_COMPLETED)
            pending.clear()
            pending.update(pending_rem)
            for fut in done_set:
                target_rows.extend(fut.result())
                done_counter[0] += 1
                if done_counter[0] % 10 == 0:
                    logger.info("[%s] completed %d tasks...", label, done_counter[0])
        pending.add(ex.submit(fn, *fn_args))

    def _drain(pending: set, target_rows: list[dict], done_counter: list[int], label: str):
        for fut in as_completed(pending):
            target_rows.extend(fut.result())
            done_counter[0] += 1
            if done_counter[0] % 10 == 0:
                logger.info("[%s] completed %d tasks...", label, done_counter[0])
        pending.clear()

    # ------------------------------------------------------------------
    # Part 1 & 2: Extended Scenario A & B in one persistent worker pool
    # ------------------------------------------------------------------
    ext_done = [0]
    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        pending_ext: set = set()

        # Scenario A
        for oov_seed in oov_seeds:
            R_rand = compute_random_4simplex(V, seed=oov_seed)
            for r in holdout_fracs:
                block_file = cache_dir / f"ext_A_r{int(round(r * 100))}_seed{oov_seed}.csv"
                if block_file.exists():
                    ext_rows.extend(pd.read_csv(block_file).to_dict(orient="records"))
                    logger.info("Loaded cached block Extended OOV A r=%.2f seed=%d", r, oov_seed)
                    continue

                seen_mask, _ = split_vocabulary_holdout(V, holdout_frac=r, seed=oov_seed)
                idf_info = compute_seen_only_idf(dataset.presence_csr, seen_mask)
                X_seen = _restrict_presence_to_mask(dataset.presence_csr, seen_mask)
                n_empty_train = int((np.asarray(X_seen.sum(axis=1)).ravel() == 0).sum())
                frac_nonempty_test = float((np.asarray(X_full.sum(axis=1)).ravel() > 0).mean())

                E_morg_mean_tr = _mol_mean_pool(X_seen, morgan_fp)
                E_morg_mean_te = _mol_mean_pool(X_full, morgan_fp)
                E_morg_tw_tr = _mol_4view_pool(X_seen, morgan_fp, dataset.taste_probs, idf_full=None)
                E_morg_tw_te = _mol_4view_pool(X_full, morgan_fp, dataset.taste_probs, idf_full=None)
                E_morg_idft_tr = _mol_4view_pool(X_seen, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
                E_morg_idft_te_med = _mol_4view_pool(X_full, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_median_full"])
                E_morg_idft_te_naive = _mol_4view_pool(X_full, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])

                E_molf_rand_tr = _mol_4view_pool(X_seen, molformer_emb, R_rand, idf_full=None)
                E_molf_rand_te = _mol_4view_pool(X_full, molformer_emb, R_rand, idf_full=None)
                E_molf_idfrand_tr = _mol_4view_pool(X_seen, molformer_emb, R_rand, idf_full=idf_info["idf_naive_full"])
                E_molf_idfrand_te_med = _mol_4view_pool(X_full, molformer_emb, R_rand, idf_full=idf_info["idf_median_full"])

                Z_tw_svd75 = _fit_taste_tfidf_svd_seen(
                    dataset.presence_csr, seen_mask, idf_info["idf_naive_full"], dataset.taste_probs, n_components=75
                )
                E_molf_idft_tr = _mol_4view_pool(X_seen, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
                E_molf_idft_te_med = _mol_4view_pool(X_full, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_median_full"])
                Z_fus_tr, Z_fus_te = _fit_transform_oov_fusion(
                    Z_tw_svd75, Z_tw_svd75, E_molf_idft_tr, E_molf_idft_te_med, n_pca=100
                )

                # Submit slow 3072D models FIRST so they overlap with all faster models!
                pairs = [
                    ("MoLFormer_IDFRandomSimplex4View_MedianOOV", E_molf_idfrand_tr, E_molf_idfrand_te_med),
                    ("MoLFormer_RandomSimplex4View", E_molf_rand_tr, E_molf_rand_te),
                    ("Morgan_IDFTastePool_MedianOOV", E_morg_idft_tr, E_morg_idft_te_med),
                    ("Morgan_IDFTastePool_NaiveOOV", E_morg_idft_tr, E_morg_idft_te_naive),
                    ("Morgan_TasteWeightedPool", E_morg_tw_tr, E_morg_tw_te),
                    ("Morgan_MeanPool", E_morg_mean_tr, E_morg_mean_te),
                    ("TasteWeighted_TFIDF_SVD_d75", Z_tw_svd75, Z_tw_svd75),
                    ("Fusion_TasteTFIDF75_MoLF_IDFTaste_PCA100_MedianOOV", Z_fus_tr, Z_fus_te),
                ]
                meta = {
                    "scenario": "A_partial_holdout",
                    "holdout_frac": float(r),
                    "oov_seed": int(oov_seed),
                    "n_empty_train_foods": n_empty_train,
                    "frac_nonempty_test_foods": frac_nonempty_test,
                }
                for m_name, E_tr, E_te in pairs:
                    pf = cache_dir / f"ext_A_r{int(round(r * 100))}_seed{oov_seed}__{m_name}.csv"
                    if pf.exists():
                        ext_rows.extend(pd.read_csv(pf).to_dict(orient="records"))
                        ext_done[0] += 1
                    else:
                        _submit_bounded(
                            ex, pending_ext, _oov_ext_worker,
                            m_name, E_tr, E_te, dataset.y_true, dataset.n_classes,
                            None, n_splits, n_repeats, meta, str(pf),
                            target_rows=ext_rows, done_counter=ext_done, label="OOV_Ext",
                        )

        # Scenario B
        for oov_seed in oov_seeds:
            block_file = cache_dir / f"ext_B_disjoint_seed{oov_seed}.csv"
            if block_file.exists():
                ext_rows.extend(pd.read_csv(block_file).to_dict(orient="records"))
                logger.info("Loaded cached block Extended OOV B seed=%d", oov_seed)
                continue

            R_rand = compute_random_4simplex(V, seed=oov_seed)
            mask_a, mask_b = split_vocabulary_disjoint_halves(V, seed=oov_seed)
            idf_info = compute_seen_only_idf(dataset.presence_csr, mask_a)
            X_a = _restrict_presence_to_mask(dataset.presence_csr, mask_a)
            X_b = _restrict_presence_to_mask(dataset.presence_csr, mask_b)
            n_empty_train = int((np.asarray(X_a.sum(axis=1)).ravel() == 0).sum())
            nonempty_test_mask = np.asarray(X_b.sum(axis=1)).ravel() > 0
            frac_nonempty_test = float(nonempty_test_mask.mean())

            E_morg_mean_a = _mol_mean_pool(X_a, morgan_fp)
            E_morg_mean_b = _mol_mean_pool(X_b, morgan_fp)
            E_morg_tw_a = _mol_4view_pool(X_a, morgan_fp, dataset.taste_probs, idf_full=None)
            E_morg_tw_b = _mol_4view_pool(X_b, morgan_fp, dataset.taste_probs, idf_full=None)
            E_morg_idft_a = _mol_4view_pool(X_a, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
            E_morg_idft_b_med = _mol_4view_pool(X_b, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_median_full"])
            E_morg_idft_b_naive = _mol_4view_pool(X_b, morgan_fp, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])

            E_molf_rand_a = _mol_4view_pool(X_a, molformer_emb, R_rand, idf_full=None)
            E_molf_rand_b = _mol_4view_pool(X_b, molformer_emb, R_rand, idf_full=None)
            E_molf_idfrand_a = _mol_4view_pool(X_a, molformer_emb, R_rand, idf_full=idf_info["idf_naive_full"])
            E_molf_idfrand_b_med = _mol_4view_pool(X_b, molformer_emb, R_rand, idf_full=idf_info["idf_median_full"])

            Z_tw_svd75_a = _fit_taste_tfidf_svd_seen(
                dataset.presence_csr, mask_a, idf_info["idf_naive_full"], dataset.taste_probs, n_components=75
            )
            Z_tw_svd75_b = np.zeros_like(Z_tw_svd75_a, dtype=np.float32)

            E_molf_idft_a = _mol_4view_pool(X_a, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
            E_molf_idft_b_med = _mol_4view_pool(X_b, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_median_full"])
            Z_fus_a, Z_fus_b = _fit_transform_oov_fusion(
                Z_tw_svd75_a, Z_tw_svd75_b, E_molf_idft_a, E_molf_idft_b_med, n_pca=100
            )

            pairs = [
                ("MoLFormer_IDFRandomSimplex4View_MedianOOV", E_molf_idfrand_a, E_molf_idfrand_b_med),
                ("MoLFormer_RandomSimplex4View", E_molf_rand_a, E_molf_rand_b),
                ("Morgan_IDFTastePool_MedianOOV", E_morg_idft_a, E_morg_idft_b_med),
                ("Morgan_IDFTastePool_NaiveOOV", E_morg_idft_a, E_morg_idft_b_naive),
                ("Morgan_TasteWeightedPool", E_morg_tw_a, E_morg_tw_b),
                ("Morgan_MeanPool", E_morg_mean_a, E_morg_mean_b),
                ("TasteWeighted_TFIDF_SVD_d75", Z_tw_svd75_a, Z_tw_svd75_b),
                ("Fusion_TasteTFIDF75_MoLF_IDFTaste_PCA100_MedianOOV", Z_fus_a, Z_fus_b),
            ]
            meta = {
                "scenario": "B_disjoint_100pct_oov",
                "holdout_frac": 1.0,
                "oov_seed": int(oov_seed),
                "n_empty_train_foods": n_empty_train,
                "frac_nonempty_test_foods": frac_nonempty_test,
            }
            for m_name, E_tr, E_te in pairs:
                pf = cache_dir / f"ext_B_disjoint_seed{oov_seed}__{m_name}.csv"
                if pf.exists():
                    ext_rows.extend(pd.read_csv(pf).to_dict(orient="records"))
                    ext_done[0] += 1
                else:
                    _submit_bounded(
                        ex, pending_ext, _oov_ext_worker,
                        m_name, E_tr, E_te, dataset.y_true, dataset.n_classes,
                        nonempty_test_mask, n_splits, n_repeats, meta, str(pf),
                        target_rows=ext_rows, done_counter=ext_done, label="OOV_Ext",
                    )

        _drain(pending_ext, ext_rows, ext_done, label="OOV_Ext")
        logger.info("Finished ALL Extended OOV Scenario A & B tasks (%d tasks).", ext_done[0])

        # ------------------------------------------------------------------
        # Part 3: Scenario A Symmetric Control (train = test = V_seen only)
        # ------------------------------------------------------------------
        sym_done = [0]
        pending_sym: set = set()
        for oov_seed in oov_seeds:
            for r in (0.25, 0.50, 0.75):
                seen_mask, _ = split_vocabulary_holdout(V, holdout_frac=r, seed=oov_seed)
                seen_counts = np.asarray(dataset.presence_csr[:, seen_mask].sum(axis=1)).ravel().astype(np.int64)
                sym_embs = build_symmetric_seen_only_embeddings(
                    dataset.presence_csr, seen_mask, dataset.taste_probs, molformer_emb, morgan_fp
                )
                mvc_cache = PHASE3_OOV_CACHE_DIR / f"mvc_oov__A_r{int(round(r * 100))}_seed{oov_seed}.npz"
                assert mvc_cache.exists(), f"Expected Phase 3 OOV MVC cache at {mvc_cache}"
                sym_embs["MVC_TasteFormer_NoGate_d256"] = np.load(mvc_cache)["E_train"].astype(np.float32)

                meta = {
                    "scenario": "A_symmetric_seen_only",
                    "holdout_frac": float(r),
                    "oov_seed": int(oov_seed),
                    "total_empty_foods_in_V_seen": int((seen_counts == 0).sum()),
                }
                for m_name, E_m in sym_embs.items():
                    pf = cache_dir / f"sym_A_r{int(round(r * 100))}_seed{oov_seed}__{m_name}.csv"
                    if pf.exists():
                        sym_rows.extend(pd.read_csv(pf).to_dict(orient="records"))
                        sym_done[0] += 1
                    else:
                        _submit_bounded(
                            ex, pending_sym, _oov_sym_worker,
                            m_name, E_m, dataset.y_true, dataset.n_classes,
                            seen_counts, n_splits, n_repeats, meta, str(pf),
                            target_rows=sym_rows, done_counter=sym_done, label="OOV_Sym",
                        )

        _drain(pending_sym, sym_rows, sym_done, label="OOV_Sym")
        logger.info("Finished ALL Symmetric OOV Scenario A tasks (%d tasks).", sym_done[0])

    df_ext_raw = pd.DataFrame(ext_rows)
    df_ext_raw.to_csv(FINAL_REV_DIR / "oov_extended_raw.csv", index=False)

    df_ext_sum = (
        df_ext_raw.groupby(["scenario", "holdout_frac", "eval_subset", "model"], as_index=False)
        .agg(
            n_eval_folds=("fold_id", "count"),
            n_oov_seeds=("oov_seed", "nunique"),
            logreg_macro_f1_mean=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1_mean=("logreg_weighted_f1", "mean"),
            logreg_top3_acc_mean=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1_mean=("knn_cosine_k5_macro_f1", "mean"),
            knn_cosine_k5_macro_f1_std=("knn_cosine_k5_macro_f1", "std"),
            mean_empty_train_foods=("n_empty_train_foods", "mean"),
            mean_frac_nonempty_test=("frac_nonempty_test_foods", "mean"),
        )
    )
    df_ext_sum["source"] = "final_revision"

    p3_oov_path = PHASE3_DIR / "oov_summary.csv"
    if p3_oov_path.exists():
        df_p3_sum = pd.read_csv(p3_oov_path)
        df_p3_sum["source"] = "phase3"
        df_ext_sum = pd.concat([df_p3_sum, df_ext_sum], ignore_index=True)

    df_ext_sum = df_ext_sum.sort_values(
        ["scenario", "holdout_frac", "eval_subset", "logreg_macro_f1_mean"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)
    out_ext_summary.parent.mkdir(parents=True, exist_ok=True)
    df_ext_sum.to_csv(out_ext_summary, index=False)
    logger.info("Saved unified OOV extended summary (%d rows) to %s", len(df_ext_sum), out_ext_summary)

    df_sym_raw = pd.DataFrame(sym_rows)
    df_sym_raw.to_csv(FINAL_REV_DIR / "oov_symmetric_raw.csv", index=False)

    df_sym_sum = (
        df_sym_raw.groupby(["scenario", "holdout_frac", "model"], as_index=False)
        .agg(
            n_eval_folds=("fold_id", "count"),
            n_oov_seeds=("oov_seed", "nunique"),
            logreg_macro_f1_mean=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1_mean=("logreg_weighted_f1", "mean"),
            logreg_top3_acc_mean=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1_mean=("knn_cosine_k5_macro_f1", "mean"),
            knn_cosine_k5_macro_f1_std=("knn_cosine_k5_macro_f1", "std"),
            mean_empty_train_foods_per_fold=("n_empty_train_foods", "mean"),
            mean_empty_test_foods_per_fold=("n_empty_test_foods", "mean"),
            mean_nonempty_test_foods_per_fold=("n_nonempty_test_foods", "mean"),
            mean_total_empty_foods_in_V_seen=("total_empty_foods_in_V_seen", "mean"),
        )
        .sort_values(["holdout_frac", "logreg_macro_f1_mean"], ascending=[True, False])
        .reset_index(drop=True)
    )
    df_sym_sum.to_csv(out_sym_summary, index=False)
    logger.info("Saved Scenario A symmetric diagnostic (%d rows) to %s", len(df_sym_sum), out_sym_summary)
    return df_ext_sum, df_sym_sum


# ---------------------------------------------------------------------------
# Section 3.4: Extended Upper-Capped Density Control (M = 200)
# ---------------------------------------------------------------------------


def _density_ext_worker(
    model_name: str,
    X_m: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    meta: dict,
    part_file: Optional[str] = None,
) -> dict:
    if part_file is not None and Path(part_file).exists():
        return pd.read_csv(part_file).iloc[0].to_dict()
    metrics = _eval_single_model_summary_for_control(
        X=X_m, y_true=y_true, n_classes=n_classes, k_clust=30, n_splits=3, n_repeats=10
    )
    row = {"model": model_name, **meta, **metrics}
    if part_file is not None:
        pf = Path(part_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        tmp = pf.with_suffix(".tmp")
        pd.DataFrame([row]).to_csv(tmp, index=False)
        tmp.replace(pf)
    return row


def run_extended_density_capped_control(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    morgan_fp: np.ndarray,
    sub_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    max_compounds: int = 200,
    n_workers: int = 14,
    cache_dir: Path = FINAL_REV_DENSITY_CACHE,
    out_extended_csv: Path = FINAL_REV_DIR / "density_capped_extended.csv",
    out_summary_csv: Path = FINAL_REV_DIR / "density_capped_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate 8 newly requested models under uniform M=200 upper-cap & merge read-only with Phase 3's 5 models."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    orig_counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.int64)
    n_uncapped = int((orig_counts < max_compounds).sum())
    n_capped = int((orig_counts >= max_compounds).sum())
    pct_uncapped = 100.0 * n_uncapped / float(dataset.n_foods)
    pct_capped = 100.0 * n_capped / float(dataset.n_foods)
    logger.info(
        "Upper-cap M=%d breakdown: %d (%.2f%%) uncapped (<%d) vs %d (%.2f%%) capped (>=%d).",
        max_compounds, n_uncapped, pct_uncapped, max_compounds, n_capped, pct_capped, max_compounds,
    )

    new_rows: list[dict] = []
    max_inflight = max(2, n_workers + 4)
    done_cnt = 0

    with ProcessPoolExecutor(max_workers=max(1, n_workers)) as ex:
        pending: set = set()
        for sub_seed in sub_seeds:
            ds_sub = build_subsampled_dataset(dataset, max_compounds=max_compounds, seed=sub_seed)
            idf_sub, _, _ = compute_smooth_idf(ds_sub.presence_csr)
            sub_counts = np.array([len(fc) for fc in ds_sub.food_compounds], dtype=np.int64)
            R_rand = compute_random_4simplex(ds_sub.n_compounds, seed=sub_seed)

            X_morg_mean = _mol_mean_pool(ds_sub.presence_csr, morgan_fp)
            X_morg_idft = _mol_4view_pool(ds_sub.presence_csr, morgan_fp, ds_sub.taste_probs, idf_full=idf_sub)
            X_morg_pca100 = PCA(n_components=100, whiten=False, random_state=42).fit_transform(
                l2_normalize(X_morg_idft).astype(np.float64)
            ).astype(np.float32)

            X_molf_rand = _mol_4view_pool(ds_sub.presence_csr, molformer_emb, R_rand, idf_full=None)
            X_molf_idfrand = _mol_4view_pool(ds_sub.presence_csr, molformer_emb, R_rand, idf_full=idf_sub)
            X_molf_idft = _mol_4view_pool(ds_sub.presence_csr, molformer_emb, ds_sub.taste_probs, idf_full=idf_sub)
            X_molf_pca100 = PCA(n_components=100, whiten=False, random_state=42).fit_transform(
                l2_normalize(X_molf_idft).astype(np.float64)
            ).astype(np.float32)

            M_taste_sub, _ = build_sparse_4view_block_matrix(ds_sub.presence_csr, idf_sub, ds_sub.taste_probs)
            X_tw_svd75 = TruncatedSVD(n_components=75, random_state=42).fit_transform(M_taste_sub).astype(np.float32)
            X_tw_svd100 = TruncatedSVD(n_components=100, random_state=42).fit_transform(M_taste_sub).astype(np.float32)
            X_fusion = fuse_joint_pca(X_tw_svd100, X_molf_pca100, n_components=100, random_state=42)

            items = [
                ("MolEncoder::MoLFormer_IDFRandomSimplex4View", X_molf_idfrand),
                ("MolEncoder::MoLFormer_RandomSimplex4View", X_molf_rand),
                ("MorganECFP4::Morgan_IDFTastePool", X_morg_idft),
                ("MorganECFP4::Morgan_MeanPool", X_morg_mean),
                ("MorganECFP4::Morgan_IDFTastePool_PCA100", X_morg_pca100),
                ("MolEncoder::MoLFormer_IDFTastePool_PCA100", X_molf_pca100),
                ("Baseline::TasteWeighted_TFIDF_SVD_d75", X_tw_svd75),
                ("Fusion::TasteTFIDF100_MoLF_IDFTaste_PCA100", X_fusion),
            ]
            meta = {
                "max_compounds": int(max_compounds),
                "sub_seed": int(sub_seed),
                "n_uncapped_foods": n_uncapped,
                "pct_uncapped_foods": pct_uncapped,
                "n_capped_foods": n_capped,
                "pct_capped_foods": pct_capped,
                "median_compounds_after": float(np.median(sub_counts)),
                "max_compounds_after": int(sub_counts.max()),
            }

            for m_name, X_m in items:
                safe_m = m_name.replace("::", "__")
                pf = cache_dir / f"density_M{max_compounds}_seed{sub_seed}__{safe_m}.csv"
                if pf.exists():
                    new_rows.append(pd.read_csv(pf).iloc[0].to_dict())
                    done_cnt += 1
                    continue
                while len(pending) >= max_inflight:
                    done_set, rem = wait(pending, return_when=FIRST_COMPLETED)
                    pending = set(rem)
                    for fut in done_set:
                        new_rows.append(fut.result())
                        done_cnt += 1
                        if done_cnt % 5 == 0:
                            logger.info("[Density_Ext] completed %d / 40 tasks...", done_cnt)
                pending.add(ex.submit(_density_ext_worker, m_name, X_m, ds_sub.y_true, ds_sub.n_classes, meta, str(pf)))

        for fut in as_completed(pending):
            new_rows.append(fut.result())
            done_cnt += 1
            if done_cnt % 5 == 0 or done_cnt == 40:
                logger.info("[Density_Ext] completed %d / 40 tasks...", done_cnt)

    df_new = pd.DataFrame(new_rows)
    df_new["source"] = "final_revision"

    # Merge read-only with Phase 3 density control (5 models)
    p3_dens_path = PHASE3_DIR / "density_subsampled_control.csv"
    if p3_dens_path.exists():
        df_p3 = pd.read_csv(p3_dens_path)
        df_p3["n_uncapped_foods"] = n_uncapped
        df_p3["pct_uncapped_foods"] = pct_uncapped
        df_p3["n_capped_foods"] = n_capped
        df_p3["pct_capped_foods"] = pct_capped
        df_p3["source"] = "phase3"
        df_all = pd.concat([df_p3, df_new], ignore_index=True)
    else:
        df_all = df_new

    df_all = df_all.sort_values(["model", "sub_seed"]).reset_index(drop=True)
    out_extended_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_extended_csv, index=False)

    df_sum = (
        df_all.groupby(["model", "source", "max_compounds", "n_uncapped_foods", "pct_uncapped_foods", "n_capped_foods", "pct_capped_foods"], as_index=False)
        .agg(
            n_seeds=("sub_seed", "nunique"),
            logreg_macro_f1_mean=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1_mean=("logreg_weighted_f1", "mean"),
            logreg_top3_acc_mean=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1_mean=("knn_cosine_k5_macro_f1", "mean"),
            knn_cosine_k5_macro_f1_std=("knn_cosine_k5_macro_f1", "std"),
            loo_map_mean=("loo_map", "mean"),
            loo_map_std=("loo_map", "std"),
            spectral_k30_ari_mean=("spectral_k30_ari", "mean"),
            spectral_k30_ami_mean=("spectral_k30_ami", "mean"),
            spectral_k30_ami_std=("spectral_k30_ami", "std"),
            spectral_k30_nmi_mean=("spectral_k30_nmi", "mean"),
            spectral_k30_mapped_macro_f1_mean=("spectral_k30_mapped_macro_f1", "mean"),
            ward_k30_ami_mean=("ward_k30_ami", "mean"),
        )
        .sort_values("logreg_macro_f1_mean", ascending=False)
        .reset_index(drop=True)
    )
    df_sum.to_csv(out_summary_csv, index=False)
    logger.info("Saved density-capped extended (%d rows) & summary (%d rows) to %s", len(df_all), len(df_sum), out_summary_csv)
    return df_all, df_sum
