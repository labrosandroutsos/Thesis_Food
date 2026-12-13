"""Phase 3 Block 2: Out-of-Vocabulary (OOV) Compound Generalization Stress Test.

Tests whether frozen molecular LMs and MVC-TasteFormer generalize to unseen chemical
compounds where sparse TF-IDF + SVD cannot, and quantifies Naive (df=0) vs. Median-IDF
fallback behavior on OOV compounds.

Scenario A: Partial vocabulary holdout r in {0.0, 0.25, 0.50, 0.75} across 5 OOV seeds.
Scenario B: Strict 100% disjoint-vocabulary transfer (50/50 V_A vs. V_B, V_A cap V_B = empty)
            across 5 OOV seeds, evaluated on both all test foods and non-empty test foods.

Strictly unsupervised fitting on V_seen (or V_A); zero OOV compound frequencies ever read
during IDF/SVD/Transformer fitting.
"""

from __future__ import annotations

import logging
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_distances
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import _fit_predict_logreg_fold, _safe_top3_accuracy
from food_embeddings.ablations_and_controls import (
    PHASE3_DIR,
    infer_mvc_loo_embeddings,
    train_mvc_loo,
)
from food_embeddings.utils import DEFAULT_SEEDS, l2_normalize

logger = logging.getLogger(__name__)

PHASE3_OOV_CACHE_DIR = PHASE3_DIR / "cache" / "oov"


def split_vocabulary_holdout(
    n_compounds: int,
    holdout_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically partition V compounds into disjoint (seen_mask, oov_mask).

    Uses a single permutation per seed so increasing `holdout_frac` produces nested holdouts.
    """
    if not (0.0 <= holdout_frac < 1.0):
        raise ValueError(f"holdout_frac must be in [0, 1), got {holdout_frac}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_compounds)
    n_oov = int(round(holdout_frac * n_compounds))
    oov_mask = np.zeros(n_compounds, dtype=bool)
    if n_oov > 0:
        oov_mask[perm[:n_oov]] = True
    seen_mask = ~oov_mask
    assert not np.any(seen_mask & oov_mask), "V_seen and V_oov must be strictly disjoint!"
    assert int(seen_mask.sum() + oov_mask.sum()) == n_compounds
    return seen_mask, oov_mask


def split_vocabulary_disjoint_halves(
    n_compounds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically split V compounds 50/50 into strictly disjoint halves (V_A, V_B)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_compounds)
    half = n_compounds // 2
    mask_a = np.zeros(n_compounds, dtype=bool)
    mask_a[perm[:half]] = True
    mask_b = ~mask_a
    assert not np.any(mask_a & mask_b), "V_A and V_B must be strictly disjoint!"
    assert int(mask_a.sum() + mask_b.sum()) == n_compounds
    return mask_a, mask_b


def compute_seen_only_idf(
    presence_csr: sparse.csr_matrix,
    seen_mask: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Compute smooth IDF strictly from seen vocabulary columns (ZERO access to OOV columns).

    Returns dict containing:
      - idf_naive_full: (V,) float32 — seen gets idf_seen; OOV gets log((N+1)/(0+1)) + 1
      - idf_z_naive_full: (V,) float32 — standardized using mean/std of idf_seen ONLY
      - idf_median_full: (V,) float32 — seen gets idf_seen; OOV gets median(idf_seen)
      - idf_z_median_full: (V,) float32 — standardized using mean/std of idf_seen ONLY
      - naive_oov_value: float
      - median_oov_value: float
      - mean_seen: float
      - std_seen: float
    """
    X = presence_csr.tocsr()
    N, V = X.shape
    seen_mask = np.asarray(seen_mask, dtype=bool)
    assert seen_mask.shape == (V,) and seen_mask.any(), "seen_mask must have at least 1 seen compound"

    # Strictly slice ONLY seen columns — OOV columns are never read!
    X_seen_only = X[:, seen_mask]
    df_seen = np.asarray(X_seen_only.sum(axis=0)).ravel().astype(np.float64)
    idf_seen_only = np.log((float(N) + 1.0) / (df_seen + 1.0)) + 1.0

    naive_val = float(np.log(float(N) + 1.0) + 1.0)  # df = 0
    median_val = float(np.median(idf_seen_only))
    mean_seen = float(idf_seen_only.mean())
    std_seen = float(idf_seen_only.std()) + 1e-8

    idf_naive = np.full(V, naive_val, dtype=np.float64)
    idf_naive[seen_mask] = idf_seen_only
    idf_z_naive = (idf_naive - mean_seen) / std_seen

    idf_median = np.full(V, median_val, dtype=np.float64)
    idf_median[seen_mask] = idf_seen_only
    idf_z_median = (idf_median - mean_seen) / std_seen

    return {
        "idf_naive_full": idf_naive.astype(np.float32),
        "idf_z_naive_full": idf_z_naive.astype(np.float32),
        "idf_median_full": idf_median.astype(np.float32),
        "idf_z_median_full": idf_z_median.astype(np.float32),
        "naive_oov_value": naive_val,
        "median_oov_value": median_val,
        "mean_seen": mean_seen,
        "std_seen": std_seen,
    }


def _restrict_presence_to_mask(
    presence_csr: sparse.csr_matrix,
    col_mask: np.ndarray,
) -> sparse.csr_matrix:
    """Zero out columns outside `col_mask` while preserving shape (N, V)."""
    m = np.asarray(col_mask, dtype=np.float64)
    return presence_csr.astype(np.float64).multiply(m).tocsr()


def build_masked_idf_taste_topk_tensors(
    dataset: FoodDataset,
    idf_full: np.ndarray,
    allowed_mask: Optional[np.ndarray] = None,
    K: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build top-K compound indices/masks per (food, taste) restricted to `allowed_mask`.

    Foods with 0 compounds in `allowed_mask` receive all-True `pad_mask` rows.
    """
    N = dataset.n_foods
    V = dataset.n_compounds
    idf_64 = np.asarray(idf_full, dtype=np.float64)
    taste_probs = dataset.taste_probs.astype(np.float64)

    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r

    global_ranks = []
    for t in range(4):
        scores = idf_64 * taste_probs[:, t]
        order = np.lexsort((id_rank, -scores))
        rank_arr = np.empty(V, dtype=np.int32)
        rank_arr[order] = np.arange(V, dtype=np.int32)
        global_ranks.append(rank_arr)

    indices = np.zeros((N, 4, K), dtype=np.int64)
    pad_mask = np.ones((N, 4, K), dtype=bool)

    for i, fc in enumerate(dataset.food_compounds):
        sub_fc = fc if allowed_mask is None else fc[allowed_mask[fc]]
        m = min(len(sub_fc), K)
        if m == 0:
            continue
        for t in range(4):
            ranks = global_ranks[t][sub_fc]
            if len(sub_fc) <= K:
                top_c = sub_fc[np.argsort(ranks)]
            else:
                part = np.argpartition(ranks, K)[:K]
                top_c = sub_fc[part[np.argsort(ranks[part])]]
            indices[i, t, :m] = top_c
            pad_mask[i, t, :m] = False

    return indices, pad_mask


def _mol_mean_pool(presence_masked: sparse.csr_matrix, mol_emb: np.ndarray) -> np.ndarray:
    """Mean pool frozen molecular embeddings; empty foods map cleanly to zero vectors."""
    X = presence_masked.astype(np.float64)
    E = np.asarray(mol_emb, dtype=np.float64)
    counts = np.asarray(X.sum(axis=1)).ravel()
    out = np.zeros((X.shape[0], E.shape[1]), dtype=np.float32)
    nonempty = counts > 0
    if nonempty.any():
        out[nonempty] = ((X[nonempty] @ E) / counts[nonempty, None]).astype(np.float32)
    return out


def _mol_4view_pool(
    presence_masked: sparse.csr_matrix,
    mol_emb: np.ndarray,
    taste_probs: np.ndarray,
    idf_full: Optional[np.ndarray] = None,
) -> np.ndarray:
    """4-view L2-normalized pooling (taste_weighted or idf_taste); empty foods map to zero vectors."""
    X = presence_masked.astype(np.float64)
    E = np.asarray(mol_emb, dtype=np.float64)
    tp = np.asarray(taste_probs, dtype=np.float64)
    idf_64 = np.asarray(idf_full, dtype=np.float64) if idf_full is not None else None
    N = X.shape[0]
    d_mol = E.shape[1]

    blocks = []
    for t in range(4):
        w_t = tp[:, t] if idf_64 is None else (idf_64 * tp[:, t])
        W_t = X.multiply(w_t).tocsr()
        denom = np.asarray(W_t.sum(axis=1)).ravel()
        U_t = np.zeros((N, d_mol), dtype=np.float32)
        pos = denom > 1e-12
        if pos.any():
            U_t[pos] = ((W_t[pos] @ E) / (denom[pos, None] + 1e-8)).astype(np.float32)
        blocks.append(l2_normalize(U_t))
    return np.concatenate(blocks, axis=1).astype(np.float32)


def _safe_cosine_dist_cross(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise cosine distances between rows of A and B; zero vectors have distance 1.0."""
    A_l2 = l2_normalize(A).astype(np.float64)
    B_l2 = l2_normalize(B).astype(np.float64)
    D = np.clip(cosine_distances(A_l2, B_l2), 0.0, 2.0)
    a_zero = np.linalg.norm(A, axis=1) <= 1e-12
    b_zero = np.linalg.norm(B, axis=1) <= 1e-12
    if a_zero.any():
        D[a_zero, :] = 1.0
    if b_zero.any():
        D[:, b_zero] = 1.0
    return D


def evaluate_asymmetric_probes(
    E_train: np.ndarray,
    E_test: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    test_nonempty_mask: Optional[np.ndarray] = None,
    n_splits: int = 3,
    n_repeats: int = 5,
    cv_random_state: int = 42,
) -> list[dict]:
    """Run RepeatedStratifiedKFold(3, 5) training probes on E_train[tr] and testing on E_test[val].

    Returns fold rows for `all_test` (and `nonempty_test` if `test_nonempty_mask` is provided).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    rskf = RepeatedStratifiedKFold(
        n_splits=n_splits, n_repeats=n_repeats, random_state=cv_random_state
    )
    D_test_train = _safe_cosine_dist_cross(E_test, E_train)
    D_train_train = _safe_cosine_dist_cross(E_train, E_train)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for fold_id, (tr_idx, val_idx) in enumerate(rskf.split(E_train, y_true)):
            y_tr = y_true[tr_idx]
            y_val = y_true[val_idx]

            lr_pred, lr_proba = _fit_predict_logreg_fold(
                E_train[tr_idx], y_tr, E_test[val_idx], n_classes=n_classes, inner_splits=2
            )

            eff_k = min(5, len(tr_idx))
            knn = KNeighborsClassifier(n_neighbors=eff_k, metric="precomputed")
            knn.fit(D_train_train[np.ix_(tr_idx, tr_idx)], y_tr)
            knn_pred = knn.predict(D_test_train[np.ix_(val_idx, tr_idx)])

            eval_subsets = [("all_test", np.ones(len(val_idx), dtype=bool))]
            if test_nonempty_mask is not None:
                eval_subsets.append(("nonempty_test", test_nonempty_mask[val_idx]))

            for subset_name, smask in eval_subsets:
                if not np.any(smask):
                    continue
                yv_sub = y_val[smask]
                lp_sub = lr_pred[smask]
                lpr_sub = lr_proba[smask]
                kp_sub = knn_pred[smask]
                rows.append(
                    {
                        "eval_subset": subset_name,
                        "fold_id": int(fold_id),
                        "n_test_eval": int(smask.sum()),
                        "logreg_macro_f1": float(f1_score(yv_sub, lp_sub, average="macro", zero_division=0)),
                        "logreg_weighted_f1": float(f1_score(yv_sub, lp_sub, average="weighted", zero_division=0)),
                        "logreg_top3_acc": _safe_top3_accuracy(yv_sub, lpr_sub, n_classes),
                        "knn_cosine_k5_macro_f1": float(f1_score(yv_sub, kp_sub, average="macro", zero_division=0)),
                    }
                )
    return rows


def _build_or_load_oov_mvc_embeddings(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf_info: dict,
    train_mask: np.ndarray,
    test_mask: Optional[np.ndarray],
    cache_tag: str,
    epochs: int,
    batch_size: int,
    seed: int,
    cache_dir: Path = PHASE3_OOV_CACHE_DIR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train MVC_TasteFormer_NoGate_d256 strictly on `train_mask` and infer on train & test masks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"mvc_oov__{cache_tag}.npz"
    if cache_file.exists():
        data = np.load(cache_file)
        return (
            data["E_train"].astype(np.float32),
            data["E_test_naive"].astype(np.float32),
            data["E_test_median"].astype(np.float32),
        )

    idf_seen_naive = idf_info["idf_naive_full"]
    idf_z_seen_naive = idf_info["idf_z_naive_full"]
    idf_seen_median = idf_info["idf_median_full"]
    idf_z_seen_median = idf_info["idf_z_median_full"]

    # Training views strictly restricted to train_mask (V_seen or V_A)
    train_idx, train_pad = build_masked_idf_taste_topk_tensors(
        dataset, idf_seen_naive, allowed_mask=train_mask, K=64
    )

    logger.info("Training OOV MVC_TasteFormer_NoGate_d256 [%s] (epochs=%d, seed=%d)...", cache_tag, epochs, seed)
    res = train_mvc_loo(
        dataset=dataset,
        mol_embeddings=molformer_emb,
        idf=idf_seen_naive,
        idf_z=idf_z_seen_naive,
        view_indices=train_idx,
        view_pad_masks=train_pad,
        K=64,
        d_h=64,
        use_idf_input=True,
        use_rank_pe=False,
        pooling_mode="scaled_cosine",
        p_drop=0.20,
        tau=0.1,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        return_model=True,
    )
    assert res.model is not None
    E_train = res.embeddings

    # Test views under NaiveOOV (df=0) and MedianOOV (median(idf_seen))
    test_idx_naive, test_pad_naive = build_masked_idf_taste_topk_tensors(
        dataset, idf_seen_naive, allowed_mask=test_mask, K=64
    )
    comp_feats_naive = np.concatenate(
        [molformer_emb.astype(np.float32), dataset.taste_probs.astype(np.float32), idf_z_seen_naive[:, None]],
        axis=1,
    )
    E_test_naive, _ = infer_mvc_loo_embeddings(
        res.model, comp_feats_naive, test_idx_naive, test_pad_naive, batch_size=batch_size
    )

    test_idx_median, test_pad_median = build_masked_idf_taste_topk_tensors(
        dataset, idf_seen_median, allowed_mask=test_mask, K=64
    )
    comp_feats_median = np.concatenate(
        [molformer_emb.astype(np.float32), dataset.taste_probs.astype(np.float32), idf_z_seen_median[:, None]],
        axis=1,
    )
    E_test_median, _ = infer_mvc_loo_embeddings(
        res.model, comp_feats_median, test_idx_median, test_pad_median, batch_size=batch_size
    )

    np.savez_compressed(
        cache_file,
        E_train=E_train,
        E_test_naive=E_test_naive,
        E_test_median=E_test_median,
    )
    return E_train, E_test_naive, E_test_median


def _oov_eval_worker(
    model_name: str,
    E_tr: np.ndarray,
    E_te: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
    test_nonempty_mask: Optional[np.ndarray],
    n_splits: int,
    n_repeats: int,
    meta_fields: dict,
) -> list[dict]:
    """Worker to evaluate one OOV (scenario, r, oov_seed, model) pair across repeated stratified CV."""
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
    return fold_rows


def run_oov_stress_test(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    oov_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    holdout_fracs: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75),
    epochs: int = 100,
    batch_size: int = 64,
    n_splits: int = 3,
    n_repeats: int = 5,
    n_workers: int = 8,
    out_csv: Path = PHASE3_DIR / "oov_stress_test.csv",
    summary_csv: Path = PHASE3_DIR / "oov_summary.csv",
    cache_dir: Path = PHASE3_OOV_CACHE_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Scenario A (partial holdout) and Scenario B (100% disjoint halves) OOV benchmarks."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    N, V = dataset.n_foods, dataset.n_compounds
    all_mask = np.ones(V, dtype=bool)
    X_full = dataset.presence_csr.astype(np.float64)

    def _run_model_pairs(
        model_pairs: list[tuple[str, np.ndarray, np.ndarray]],
        nonempty_mask: Optional[np.ndarray],
        meta_fields: dict,
    ) -> list[dict]:
        part_rows: list[dict] = []
        if n_workers <= 1 or len(model_pairs) <= 1:
            for m_name, E_tr, E_te in model_pairs:
                part_rows.extend(
                    _oov_eval_worker(
                        m_name, E_tr, E_te, dataset.y_true, dataset.n_classes,
                        nonempty_mask, n_splits, n_repeats, meta_fields,
                    )
                )
        else:
            with ProcessPoolExecutor(max_workers=min(n_workers, len(model_pairs))) as ex:
                futs = [
                    ex.submit(
                        _oov_eval_worker,
                        m_name, E_tr, E_te, dataset.y_true, dataset.n_classes,
                        nonempty_mask, n_splits, n_repeats, meta_fields,
                    )
                    for m_name, E_tr, E_te in model_pairs
                ]
                for fut in as_completed(futs):
                    part_rows.extend(fut.result())
        return part_rows

    # ------------------------------------------------------------------
    # Scenario A: Partial Vocabulary Holdout r in {0.0, 0.25, 0.50, 0.75}
    # ------------------------------------------------------------------
    for oov_seed in oov_seeds:
        for r in holdout_fracs:
            part_file = cache_dir / f"eval_A_r{int(round(r * 100))}_seed{oov_seed}.csv"
            if part_file.exists():
                df_part = pd.read_csv(part_file)
                all_rows.extend(df_part.to_dict(orient="records"))
                logger.info("Loaded cached OOV Scenario A r=%.2f seed=%d (%d rows)", r, oov_seed, len(df_part))
                continue

            seen_mask, oov_mask = split_vocabulary_holdout(V, holdout_frac=r, seed=oov_seed)
            idf_info = compute_seen_only_idf(dataset.presence_csr, seen_mask)

            X_seen = _restrict_presence_to_mask(dataset.presence_csr, seen_mask)
            train_counts = np.asarray(X_seen.sum(axis=1)).ravel()
            n_empty_train = int((train_counts == 0).sum())
            test_counts = np.asarray(X_full.sum(axis=1)).ravel()
            frac_nonempty_test = float((test_counts > 0).mean())

            # 1. TFIDF_SVD_d100 fitted strictly on V_seen (test OOV columns zeroed/ignored)
            X_seen_cols = dataset.presence_csr[:, seen_mask]
            tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
            X_seen_tfidf = tfidf.fit_transform(X_seen_cols)
            eff_d = min(100, X_seen_tfidf.shape[0] - 1, X_seen_tfidf.shape[1] - 1)
            svd = TruncatedSVD(n_components=eff_d, random_state=42)
            Z_tfidf_seen = svd.fit_transform(X_seen_tfidf).astype(np.float32)

            # 2. Frozen MoLFormer MeanPool & TasteWeightedPool (zero IDF dependency)
            E_mean_tr = _mol_mean_pool(X_seen, molformer_emb)
            E_mean_te = _mol_mean_pool(X_full, molformer_emb)

            E_tw_tr = _mol_4view_pool(X_seen, molformer_emb, dataset.taste_probs, idf_full=None)
            E_tw_te = _mol_4view_pool(X_full, molformer_emb, dataset.taste_probs, idf_full=None)

            # 3. Frozen MoLFormer IDFTastePool (Naive df=0 vs. Median-IDF)
            E_idft_tr = _mol_4view_pool(X_seen, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
            E_idft_te_naive = _mol_4view_pool(X_full, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
            E_idft_te_median = _mol_4view_pool(X_full, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_median_full"])

            # 4. MVC_TasteFormer_NoGate_d256 trained strictly on V_seen
            E_mvc_tr, E_mvc_te_naive, E_mvc_te_median = _build_or_load_oov_mvc_embeddings(
                dataset=dataset,
                molformer_emb=molformer_emb,
                idf_info=idf_info,
                train_mask=seen_mask,
                test_mask=all_mask,
                cache_tag=f"A_r{int(round(r * 100))}_seed{oov_seed}",
                epochs=epochs,
                batch_size=batch_size,
                seed=oov_seed,
                cache_dir=cache_dir,
            )

            model_pairs = [
                ("TFIDF_SVD_d100", Z_tfidf_seen, Z_tfidf_seen),
                ("MoLFormer_MeanPool", E_mean_tr, E_mean_te),
                ("MoLFormer_TasteWeightedPool", E_tw_tr, E_tw_te),
                ("MoLFormer_IDFTastePool_NaiveOOV", E_idft_tr, E_idft_te_naive),
                ("MoLFormer_IDFTastePool_MedianOOV", E_idft_tr, E_idft_te_median),
                ("MVC_TasteFormer_NoGate_d256_NaiveOOV", E_mvc_tr, E_mvc_te_naive),
                ("MVC_TasteFormer_NoGate_d256_MedianOOV", E_mvc_tr, E_mvc_te_median),
            ]
            meta_fields = {
                "scenario": "A_partial_holdout",
                "holdout_frac": float(r),
                "oov_seed": int(oov_seed),
                "n_empty_train_foods": n_empty_train,
                "frac_nonempty_test_foods": frac_nonempty_test,
                "naive_oov_idf": float(idf_info["naive_oov_value"]),
                "median_oov_idf": float(idf_info["median_oov_value"]),
            }
            part_rows = _run_model_pairs(model_pairs, None, meta_fields)
            pd.DataFrame(part_rows).to_csv(part_file, index=False)
            all_rows.extend(part_rows)
            logger.info("Completed OOV Scenario A r=%.2f seed=%d (empty_train=%d)", r, oov_seed, n_empty_train)

    # ------------------------------------------------------------------
    # Scenario B: Strict 100% Disjoint-Vocabulary Transfer (V_A vs V_B)
    # ------------------------------------------------------------------
    for oov_seed in oov_seeds:
        part_file = cache_dir / f"eval_B_disjoint_seed{oov_seed}.csv"
        if part_file.exists():
            df_part = pd.read_csv(part_file)
            all_rows.extend(df_part.to_dict(orient="records"))
            logger.info("Loaded cached OOV Scenario B seed=%d (%d rows)", oov_seed, len(df_part))
            continue

        mask_a, mask_b = split_vocabulary_disjoint_halves(V, seed=oov_seed)
        idf_info = compute_seen_only_idf(dataset.presence_csr, mask_a)

        X_a = _restrict_presence_to_mask(dataset.presence_csr, mask_a)
        X_b = _restrict_presence_to_mask(dataset.presence_csr, mask_b)

        train_counts = np.asarray(X_a.sum(axis=1)).ravel()
        test_counts = np.asarray(X_b.sum(axis=1)).ravel()
        n_empty_train = int((train_counts == 0).sum())
        nonempty_test_mask = test_counts > 0
        frac_nonempty_test = float(nonempty_test_mask.mean())

        # 1. TFIDF_SVD_d100 fitted strictly on V_A; on V_B (zero shared IDs), test matrix is exact zeros
        X_a_cols = dataset.presence_csr[:, mask_a]
        tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        X_a_tfidf = tfidf.fit_transform(X_a_cols)
        eff_d = min(100, X_a_tfidf.shape[0] - 1, X_a_tfidf.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_d, random_state=42)
        Z_tfidf_a = svd.fit_transform(X_a_tfidf).astype(np.float32)
        Z_tfidf_b = np.zeros_like(Z_tfidf_a, dtype=np.float32)

        # 2. Frozen MoLFormer MeanPool & TasteWeightedPool
        E_mean_a = _mol_mean_pool(X_a, molformer_emb)
        E_mean_b = _mol_mean_pool(X_b, molformer_emb)

        E_tw_a = _mol_4view_pool(X_a, molformer_emb, dataset.taste_probs, idf_full=None)
        E_tw_b = _mol_4view_pool(X_b, molformer_emb, dataset.taste_probs, idf_full=None)

        # 3. Frozen MoLFormer IDFTastePool (Naive df=0 vs. Median-IDF on V_B)
        E_idft_a = _mol_4view_pool(X_a, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
        E_idft_b_naive = _mol_4view_pool(X_b, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_naive_full"])
        E_idft_b_median = _mol_4view_pool(X_b, molformer_emb, dataset.taste_probs, idf_full=idf_info["idf_median_full"])

        # 4. MVC_TasteFormer_NoGate_d256 trained strictly on V_A, evaluated strictly on V_B
        E_mvc_a, E_mvc_b_naive, E_mvc_b_median = _build_or_load_oov_mvc_embeddings(
            dataset=dataset,
            molformer_emb=molformer_emb,
            idf_info=idf_info,
            train_mask=mask_a,
            test_mask=mask_b,
            cache_tag=f"B_disjoint_seed{oov_seed}",
            epochs=epochs,
            batch_size=batch_size,
            seed=oov_seed,
            cache_dir=cache_dir,
        )

        model_pairs = [
            ("TFIDF_SVD_d100", Z_tfidf_a, Z_tfidf_b),
            ("MoLFormer_MeanPool", E_mean_a, E_mean_b),
            ("MoLFormer_TasteWeightedPool", E_tw_a, E_tw_b),
            ("MoLFormer_IDFTastePool_NaiveOOV", E_idft_a, E_idft_b_naive),
            ("MoLFormer_IDFTastePool_MedianOOV", E_idft_a, E_idft_b_median),
            ("MVC_TasteFormer_NoGate_d256_NaiveOOV", E_mvc_a, E_mvc_b_naive),
            ("MVC_TasteFormer_NoGate_d256_MedianOOV", E_mvc_a, E_mvc_b_median),
        ]
        meta_fields = {
            "scenario": "B_disjoint_100pct_oov",
            "holdout_frac": 1.0,
            "oov_seed": int(oov_seed),
            "n_empty_train_foods": n_empty_train,
            "frac_nonempty_test_foods": frac_nonempty_test,
            "naive_oov_idf": float(idf_info["naive_oov_value"]),
            "median_oov_idf": float(idf_info["median_oov_value"]),
        }
        part_rows = _run_model_pairs(model_pairs, nonempty_test_mask, meta_fields)
        pd.DataFrame(part_rows).to_csv(part_file, index=False)
        all_rows.extend(part_rows)
        logger.info(
            "Completed OOV Scenario B seed=%d (empty_train=%d, frac_nonempty_test=%.4f)",
            oov_seed, n_empty_train, frac_nonempty_test,
        )

    df_all = pd.DataFrame(all_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_all.to_csv(out_csv, index=False)

    # Aggregated summary by (scenario, holdout_frac, eval_subset, model)
    summary = (
        df_all.groupby(["scenario", "holdout_frac", "eval_subset", "model"], as_index=False)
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
        .sort_values(["scenario", "holdout_frac", "eval_subset", "logreg_macro_f1_mean"], ascending=[True, True, True, False])
        .reset_index(drop=True)
    )
    summary.to_csv(summary_csv, index=False)
    logger.info("Saved OOV stress test (%d rows) & summary (%d rows) to %s", len(df_all), len(summary), summary_csv)
    return df_all, summary
