"""Final Pre-Submission Audit Block 1: Frequency-Stratified Intact Taste-Profile Permutation Test.

Strictly isolated under `results/final_audit/` (zero edits to prior phases).
Always loads taste probabilities via `food_embeddings.data` (never raw swapped CSV headers).

Tests (B = 199 permutations each, 6 workers max, single-threaded BLAS):
1. Ungated `Taste-TFIDF-SVD (75D)` — Frequency-Stratified intact p(c) shuffles (seeds 1000..1198).
2. Ungated `Taste-TFIDF-SVD (75D)` — Unrestricted intact p(c) shuffles across all 55,747 compounds (seeds 2000..2198).
3. Soft-Gated `CG-Soft2-Taste-SVD (75D)` — Frequency-Stratified intact p(c) shuffles BEFORE (1 - p_oth)^2 gating (seeds 3000..3198).
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from food_embeddings.data import FoodDataset
from food_embeddings.fingerprints_and_sparse4v import build_sparse_4view_block_matrix
from food_embeddings.diagnostics import (
    _partition_size_and_purity_stats,
    _spectral_cosine_partition,
)
from food_embeddings.confidence_gating import compute_confidence_gated_weights
from food_embeddings.utils import RESULTS_DIR

logger = logging.getLogger(__name__)

AUDIT_DIR = RESULTS_DIR / "final_audit"
AUDIT_CACHE_DIR = AUDIT_DIR / "cache"


def ensure_audit_dirs(base_dir: Path = AUDIT_DIR) -> None:
    for d in (base_dir, base_dir / "cache"):
        d.mkdir(parents=True, exist_ok=True)


def build_frequency_strata(
    df_counts: np.ndarray,
    min_size: int = 20,
) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Group active compounds by exact df(c), merging sparse high-df tail downward until every stratum >= min_size."""
    df_int = np.asarray(df_counts, dtype=np.int64)
    uniq_dfs = np.sort(np.unique(df_int))[::-1]  # descending from highest df

    strata: list[np.ndarray] = []
    meta_rows: list[dict] = []

    buf_idx: list[np.ndarray] = []
    buf_dfs: list[int] = []
    buf_n = 0

    for d_val in uniq_dfs:
        idx = np.flatnonzero(df_int == d_val)
        buf_idx.append(idx)
        buf_dfs.append(int(d_val))
        buf_n += len(idx)
        if buf_n >= min_size:
            merged = np.concatenate(buf_idx).astype(np.int64)
            strata.append(merged)
            meta_rows.append(
                {
                    "stratum_id": len(strata) - 1,
                    "df_min": int(min(buf_dfs)),
                    "df_max": int(max(buf_dfs)),
                    "n_compounds": int(len(merged)),
                }
            )
            buf_idx = []
            buf_dfs = []
            buf_n = 0

    # If leftover tail at bottom has < min_size, merge into the last finalized stratum
    if buf_n > 0:
        leftover = np.concatenate(buf_idx).astype(np.int64)
        if strata:
            strata[-1] = np.concatenate([strata[-1], leftover]).astype(np.int64)
            meta_rows[-1]["df_min"] = int(min(meta_rows[-1]["df_min"], min(buf_dfs)))
            meta_rows[-1]["n_compounds"] = int(len(strata[-1]))
        else:
            strata.append(leftover)
            meta_rows.append(
                {
                    "stratum_id": 0,
                    "df_min": int(min(buf_dfs)),
                    "df_max": int(max(buf_dfs)),
                    "n_compounds": int(len(leftover)),
                }
            )

    df_strata = pd.DataFrame(meta_rows)
    assert int(df_strata["n_compounds"].sum()) == len(df_int)
    assert int(df_strata["n_compounds"].min()) >= min_size
    return strata, df_strata


def permute_intact_taste_profiles(
    taste_probs: np.ndarray,
    strata: list[np.ndarray] | None,
    seed: int,
    stratified: bool = True,
) -> np.ndarray:
    """Permute intact 4-score taste vectors either within frequency strata or globally across all V compounds."""
    tp = np.asarray(taste_probs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    V = tp.shape[0]
    p_perm = np.empty_like(tp)

    if stratified:
        assert strata is not None
        for idx in strata:
            perm = rng.permutation(idx)
            p_perm[idx] = tp[perm]
    else:
        perm = rng.permutation(V)
        p_perm[:] = tp[perm]

    return p_perm


def _eval_sparse_4v_svd75_spectral30(
    presence_csr: sparse.csr_matrix,
    idf: np.ndarray,
    weights_4: np.ndarray,
    y_true: np.ndarray,
    n_classes: int,
) -> dict[str, float]:
    """Exact frozen Taste-TFIDF-SVD (75D) + Spectral Cosine (k=30) pipeline."""
    M, _ = build_sparse_4view_block_matrix(presence_csr, idf, weights_4)
    Z = TruncatedSVD(n_components=75, random_state=42).fit_transform(M).astype(np.float32)
    yp = _spectral_cosine_partition(Z, k=30)
    st = _partition_size_and_purity_stats(y_true, yp, n_classes)
    return {
        "ami": float(st["ami"]),
        "ari": float(st["ari"]),
        "mapped_macro_f1": float(st["mapped_macro_f1"]),
    }


_PERM_CTX: dict = {}


def _init_perm_worker(
    presence_csr: sparse.csr_matrix,
    idf: np.ndarray,
    taste_probs: np.ndarray,
    strata: list[np.ndarray],
    y_true: np.ndarray,
    n_classes: int,
) -> None:
    _PERM_CTX["presence_csr"] = presence_csr
    _PERM_CTX["idf"] = idf
    _PERM_CTX["taste_probs"] = taste_probs
    _PERM_CTX["strata"] = strata
    _PERM_CTX["y_true"] = y_true
    _PERM_CTX["n_classes"] = n_classes


def _perm_single_worker(test_name: str, seed: int, stratified: bool, apply_soft2: bool) -> dict:
    p_perm = permute_intact_taste_profiles(
        _PERM_CTX["taste_probs"],
        strata=_PERM_CTX["strata"] if stratified else None,
        seed=seed,
        stratified=stratified,
    )
    w_use = compute_confidence_gated_weights(p_perm, "soft2") if apply_soft2 else p_perm
    m = _eval_sparse_4v_svd75_spectral30(
        _PERM_CTX["presence_csr"],
        _PERM_CTX["idf"],
        w_use,
        _PERM_CTX["y_true"],
        _PERM_CTX["n_classes"],
    )
    return {
        "test_name": test_name,
        "perm_seed": int(seed),
        "stratified": bool(stratified),
        "apply_soft2": bool(apply_soft2),
        **m,
    }


def run_frequency_stratified_permutation_tests(
    dataset: FoodDataset,
    idf: np.ndarray,
    n_perms: int = 199,
    n_workers: int = 6,
    out_strata_csv: Path = AUDIT_DIR / "perm_strata_summary.csv",
    out_raw_csv: Path = AUDIT_DIR / "perm_test_raw.csv",
    out_summary_csv: Path = AUDIT_DIR / "perm_test_summary.csv",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run all 3 intact taste-profile permutation tests (B=199 each)."""
    ensure_audit_dirs(AUDIT_DIR)

    df_counts = np.asarray(dataset.presence_csr.sum(axis=0)).ravel().astype(np.int64)
    strata, df_strata = build_frequency_strata(df_counts, min_size=20)
    df_strata.to_csv(out_strata_csv, index=False)
    logger.info(
        "Built %d frequency strata (min_n=%d, max_n=%d, total=%d) -> %s",
        len(strata), int(df_strata["n_compounds"].min()), int(df_strata["n_compounds"].max()),
        int(df_strata["n_compounds"].sum()), out_strata_csv,
    )

    # Observed scores (verify exact agreement with main benchmark: 0.3529 & 0.3564)
    obs_ungated = _eval_sparse_4v_svd75_spectral30(
        dataset.presence_csr, idf, dataset.taste_probs, dataset.y_true, dataset.n_classes
    )
    w_soft2_obs = compute_confidence_gated_weights(dataset.taste_probs, "soft2")
    obs_soft2 = _eval_sparse_4v_svd75_spectral30(
        dataset.presence_csr, idf, w_soft2_obs, dataset.y_true, dataset.n_classes
    )
    logger.info(
        "Observed Taste-TFIDF-SVD (75D): AMI=%.4f, ARI=%.4f, MapF1=%.4f | CG-Soft2 (75D): AMI=%.4f, ARI=%.4f, MapF1=%.4f",
        obs_ungated["ami"], obs_ungated["ari"], obs_ungated["mapped_macro_f1"],
        obs_soft2["ami"], obs_soft2["ari"], obs_soft2["mapped_macro_f1"],
    )

    test_specs = [
        ("Test1_Ungated_FreqStratified", 1000, True, False, obs_ungated),
        ("Test2_Ungated_Unrestricted", 2000, False, False, obs_ungated),
        ("Test3_CGSoft2_FreqStratified", 3000, True, True, obs_soft2),
    ]

    all_raw_rows: list[dict] = []
    sum_rows: list[dict] = []

    eff_w = min(max(1, n_workers), 6)
    with ProcessPoolExecutor(
        max_workers=eff_w,
        initializer=_init_perm_worker,
        initargs=(
            dataset.presence_csr,
            idf,
            dataset.taste_probs.astype(np.float64),
            strata,
            dataset.y_true,
            dataset.n_classes,
        ),
    ) as ex:
        for test_name, seed_start, stratified, apply_soft2, obs_dict in test_specs:
            cp = AUDIT_CACHE_DIR / f"perm_{test_name}_B{n_perms}.pkl"
            if cp.exists():
                with open(cp, "rb") as fh:
                    t_rows = pickle.load(fh)
                logger.info("Loaded cached permutation results for %s (%d runs)", test_name, len(t_rows))
            else:
                t0 = time.perf_counter()
                seeds = list(range(seed_start, seed_start + n_perms))
                futs = [ex.submit(_perm_single_worker, test_name, s, stratified, apply_soft2) for s in seeds]
                t_rows = []
                done = 0
                for fut in as_completed(futs):
                    t_rows.append(fut.result())
                    done += 1
                    if done % 50 == 0 or done == n_perms:
                        logger.info("Permutation [%s]: %d / %d done (%.1fs)", test_name, done, n_perms, time.perf_counter() - t0)
                t_rows.sort(key=lambda r: r["perm_seed"])
                tmp = cp.with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(t_rows, fh)
                tmp.replace(cp)

            all_raw_rows.extend(t_rows)
            df_t = pd.DataFrame(t_rows)
            for metric in ("ami", "ari", "mapped_macro_f1"):
                vals = df_t[metric].to_numpy(dtype=np.float64)
                obs_v = float(obs_dict[metric])
                n_ge = int((vals >= obs_v).sum())
                p_upper = float((1 + n_ge) / (1 + len(vals)))
                sum_rows.append(
                    {
                        "test_name": test_name,
                        "metric": metric,
                        "n_perms": int(len(vals)),
                        "stratified": bool(stratified),
                        "apply_soft2": bool(apply_soft2),
                        "observed": obs_v,
                        "null_mean": float(vals.mean()),
                        "null_std": float(vals.std(ddof=1)),
                        "null_p025": float(np.percentile(vals, 2.5, method="linear")),
                        "null_p975": float(np.percentile(vals, 97.5, method="linear")),
                        "null_max": float(vals.max()),
                        "delta_obs_minus_null": float(obs_v - vals.mean()),
                        "n_null_ge_obs": n_ge,
                        "p_upper": p_upper,
                    }
                )
            logger.info(
                "Summary [%s] AMI: obs=%.4f vs null=%.4f +- %.4f [%.4f, %.4f], max=%.4f, p_upper=%.4f",
                test_name,
                obs_dict["ami"],
                float(df_t["ami"].mean()),
                float(df_t["ami"].std(ddof=1)),
                float(np.percentile(df_t["ami"], 2.5)),
                float(np.percentile(df_t["ami"], 97.5)),
                float(df_t["ami"].max()),
                float((1 + int((df_t["ami"].to_numpy() >= obs_dict["ami"]).sum())) / (1 + len(df_t))),
            )

    df_raw = pd.DataFrame(all_raw_rows)
    df_sum = pd.DataFrame(sum_rows)
    df_raw.to_csv(out_raw_csv, index=False)
    df_sum.to_csv(out_summary_csv, index=False)
    return df_strata, df_raw, df_sum
