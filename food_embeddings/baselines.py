"""Unsupervised sparse/tabular baselines strictly without FlavorDB2 labels.

Implements:
1. BinaryPresence: raw (683, 55747) binary compound presence matrix.
2. TFIDF_SVD: TF-IDF transformed presence followed by TruncatedSVD (D in {100, 200, 512}).
3. DirectTasteSummary: 17-feature summary per food (mean, std, max, 90th pct for each of
   the 4 VirtuousMultiTaste probabilities + log(1 + |C(f)|)).
"""

from __future__ import annotations

import argparse
import logging
from typing import Iterable

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.utils import save_food_embedding, set_global_seed, setup_logging

logger = logging.getLogger(__name__)


def build_binary_presence(dataset: FoodDataset) -> np.ndarray:
    """Return dense float32 binary compound presence matrix (N, V)."""
    return dataset.presence_csr.toarray().astype(np.float32)


def build_tfidf_svd(
    dataset: FoodDataset,
    n_components: int,
    seed: int = 42,
) -> np.ndarray:
    """Apply TF-IDF + TruncatedSVD strictly unsupervised on presence_csr."""
    set_global_seed(seed)
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
    X_tfidf = tfidf.fit_transform(dataset.presence_csr)
    max_dim = min(n_components, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=max_dim, random_state=seed)
    Z = svd.fit_transform(X_tfidf).astype(np.float32)
    logger.info(
        "TF-IDF + SVD(D=%d, seed=%d): explained_var=%.4f",
        max_dim,
        seed,
        float(svd.explained_variance_ratio_.sum()),
    )
    return Z


def build_direct_taste_summary(dataset: FoodDataset) -> np.ndarray:
    """Compute 17D taste summary per food: [mean, std, max, q90] x 4 tastes + log(1+|C(f)|)."""
    N = dataset.n_foods
    feats = np.zeros((N, 17), dtype=np.float32)
    probs = dataset.taste_probs  # (V, 4)
    for i, comp_idx in enumerate(dataset.food_compounds):
        p = probs[comp_idx]  # (|C(f)|, 4)
        mean_v = p.mean(axis=0)
        std_v = p.std(axis=0)
        max_v = p.max(axis=0)
        q90_v = np.percentile(p, 90, axis=0)
        feats[i, 0:4] = mean_v
        feats[i, 4:8] = std_v
        feats[i, 8:12] = max_v
        feats[i, 12:16] = q90_v
        feats[i, 16] = float(np.log1p(len(comp_idx)))
    return feats


def run_all_baselines(
    dataset: FoodDataset,
    svd_dims: Iterable[int] = (100, 200, 512),
    seed: int = 42,
    save_cache: bool = True,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Compute all tabular baselines and optionally cache embeddings to disk.

    Returns dict mapping (model_family, variant, seed) -> (N, D) float32 array.
    """
    set_global_seed(seed)
    results: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Binary Presence
    X_bin = build_binary_presence(dataset)
    results[("Baseline", "BinaryPresence", seed)] = X_bin
    if save_cache:
        save_food_embedding("Baseline__BinaryPresence__seed42", X_bin, dataset.food_ids)

    # 2. TF-IDF + SVD
    for dim in svd_dims:
        Z_svd = build_tfidf_svd(dataset, n_components=dim, seed=seed)
        variant = f"TFIDF_SVD_d{dim}"
        results[("Baseline", variant, seed)] = Z_svd
        if save_cache:
            save_food_embedding(f"Baseline__{variant}__seed{seed}", Z_svd, dataset.food_ids)

    # 3. Direct Taste-Probability Summary (17D)
    X_taste = build_direct_taste_summary(dataset)
    results[("Baseline", "DirectTasteSummary_17D", seed)] = X_taste
    if save_cache:
        save_food_embedding("Baseline__DirectTasteSummary_17D__seed42", X_taste, dataset.food_ids)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run unsupervised tabular baselines.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    setup_logging()
    ds = load_dataset()
    res = run_all_baselines(ds, seed=args.seed, save_cache=True)
    for key, arr in res.items():
        print(f"{key}: shape={arr.shape}, finite={np.isfinite(arr).all()}")


if __name__ == "__main__":
    main()
