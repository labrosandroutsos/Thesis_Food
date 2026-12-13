"""Controlled Multi-View Taste-Ranked CBOW experiments and ordering/pooling ablations.

Implements strictly unsupervised Gensim Word2Vec CBOW (sg=0, min_count=1, epochs=20,
negative=10, workers=1 per model for full determinism, deterministic hashfxn) across:
- Hyperparameter grid: d in {50, 100, 150} (total 4d in {200, 400, 600}), w in {2, 5, 7, 10}
- Pooling variants: sum, mean, taste_weighted
- Ordering ablations (for best (d, w) and default d=50, w=7) across 5 seeds (42..46):
  1. taste_ranked: descending p_t(c), tie-break by compound_id
  2. random_order: 4 independent random permutations per food
  3. fixed_order: 4 taste-independent deterministic orderings (ID asc/desc, freq asc/desc)

Note on parallelism: Each individual Word2Vec instance strictly uses `workers=1` for
bit-for-bit determinism. Independent (config, view) models are dispatched across a
ThreadPoolExecutor because Gensim's Cython CBOW core releases the Python GIL (`nogil`),
giving multi-core speedup with minimal RAM overhead and zero effect on determinism.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Iterable

import numpy as np

from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.utils import (
    DEFAULT_SEEDS,
    EMBEDDINGS_CACHE_DIR,
    deterministic_hash,
    load_food_embedding,
    save_food_embedding,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def build_view_sequences(
    dataset: FoodDataset,
    ordering: str,
    seed: int = 42,
) -> list[list[list[str]]]:
    """Build 4 views of token sequences (one sentence per food) for a given ordering mode."""
    if ordering not in {"taste_ranked", "random_order", "fixed_order"}:
        raise ValueError(f"Unknown ordering mode: {ordering}")

    comp_ids = dataset.compound_ids
    taste_probs = dataset.taste_probs  # (V, 4)
    doc_freq = np.asarray(dataset.presence_csr.sum(axis=0)).ravel()

    id_rank = np.empty(len(comp_ids), dtype=np.int32)
    for r, idx in enumerate(np.argsort(comp_ids)):
        id_rank[idx] = r

    views: list[list[list[str]]] = [[] for _ in range(4)]

    if ordering == "taste_ranked":
        global_rank_per_view = []
        for t in range(4):
            order = np.lexsort((id_rank, -taste_probs[:, t]))
            rank_arr = np.empty(len(comp_ids), dtype=np.int32)
            rank_arr[order] = np.arange(len(comp_ids), dtype=np.int32)
            global_rank_per_view.append(rank_arr)

        for fc in dataset.food_compounds:
            for t in range(4):
                ranks = global_rank_per_view[t][fc]
                sorted_fc = fc[np.argsort(ranks)]
                views[t].append([comp_ids[c] for c in sorted_fc])

    elif ordering == "random_order":
        rng = np.random.default_rng(seed)
        for t in range(4):
            for fc in dataset.food_compounds:
                perm = rng.permutation(fc)
                views[t].append([comp_ids[c] for c in perm])

    elif ordering == "fixed_order":
        orders = [
            np.argsort(id_rank),
            np.argsort(-id_rank),
            np.lexsort((id_rank, doc_freq)),
            np.lexsort((id_rank, -doc_freq)),
        ]
        global_ranks = []
        for order in orders:
            rank_arr = np.empty(len(comp_ids), dtype=np.int32)
            rank_arr[order] = np.arange(len(comp_ids), dtype=np.int32)
            global_ranks.append(rank_arr)

        for fc in dataset.food_compounds:
            for t in range(4):
                ranks = global_ranks[t][fc]
                sorted_fc = fc[np.argsort(ranks)]
                views[t].append([comp_ids[c] for c in sorted_fc])

    return views


def _train_single_view_word2vec(
    sentences: list[list[str]],
    comp_ids: list[str],
    presence_csr,
    p_t: np.ndarray,
    counts: np.ndarray,
    d: int,
    window: int,
    epochs: int,
    negative: int,
    view_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train one deterministic single-worker Word2Vec CBOW view and return (sum, mean, tw) arrays."""
    from gensim.models import Word2Vec

    model = Word2Vec(
        sentences=sentences,
        vector_size=d,
        window=window,
        min_count=1,
        sg=0,
        epochs=epochs,
        negative=negative,
        workers=1,
        seed=view_seed,
        hashfxn=deterministic_hash,
    )
    V = len(comp_ids)
    wv = model.wv
    W = np.zeros((V, d), dtype=np.float32)
    for idx, cid in enumerate(comp_ids):
        W[idx] = wv[cid]
    del model

    sum_emb = (presence_csr @ W).astype(np.float32)
    mean_emb = sum_emb / np.maximum(counts[:, None], 1.0)
    weighted_num = (presence_csr @ (W * p_t[:, None])).astype(np.float32)
    weighted_den = (presence_csr @ p_t).astype(np.float32)
    tw_emb = weighted_num / (weighted_den[:, None] + 1e-8)
    return sum_emb, mean_emb, tw_emb


def _try_load_cached_cbow(
    ordering: str, d: int, window: int, seed: int, expected_food_ids: list[str]
) -> dict[str, np.ndarray] | None:
    """Return cached {sum, mean, taste_weighted} embeddings if all 3 exist and match food_ids."""
    out: dict[str, np.ndarray] = {}
    for pool_name in ("sum", "mean", "taste_weighted"):
        cache_name = f"CBOW__{ordering}_d{d}_w{window}_{pool_name}__seed{seed}"
        path = EMBEDDINGS_CACHE_DIR / f"{cache_name}.npz"
        if not path.exists():
            return None
        emb, fids = load_food_embedding(cache_name)
        if fids != expected_food_ids:
            return None
        out[pool_name] = emb
    return out


def train_multiview_cbow(
    dataset: FoodDataset,
    d: int = 50,
    window: int = 7,
    ordering: str = "taste_ranked",
    seed: int = 42,
    epochs: int = 20,
    negative: int = 10,
    views_cache: list[list[list[str]]] | None = None,
    max_view_threads: int = 4,
) -> dict[str, np.ndarray]:
    """Train 4-view Gensim CBOW and return pooled food embeddings for sum/mean/taste_weighted."""
    views = views_cache if views_cache is not None else build_view_sequences(
        dataset, ordering=ordering, seed=seed
    )

    comp_ids = dataset.compound_ids
    taste_probs = dataset.taste_probs  # (V, 4)
    counts = np.asarray(dataset.presence_csr.sum(axis=1)).ravel().astype(np.float32)

    view_results: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = [None] * 4

    if max_view_threads <= 1:
        for t in range(4):
            view_results[t] = _train_single_view_word2vec(
                views[t],
                comp_ids,
                dataset.presence_csr,
                taste_probs[:, t].astype(np.float32),
                counts,
                d,
                window,
                epochs,
                negative,
                seed * 10 + t,
            )
    else:
        with ThreadPoolExecutor(max_workers=min(max_view_threads, 4)) as ex:
            futs = {
                ex.submit(
                    _train_single_view_word2vec,
                    views[t],
                    comp_ids,
                    dataset.presence_csr,
                    taste_probs[:, t].astype(np.float32),
                    counts,
                    d,
                    window,
                    epochs,
                    negative,
                    seed * 10 + t,
                ): t
                for t in range(4)
            }
            for fut in as_completed(futs):
                t = futs[fut]
                view_results[t] = fut.result()

    out = {
        "sum": np.concatenate([view_results[t][0] for t in range(4)], axis=1).astype(np.float32),
        "mean": np.concatenate([view_results[t][1] for t in range(4)], axis=1).astype(np.float32),
        "taste_weighted": np.concatenate([view_results[t][2] for t in range(4)], axis=1).astype(np.float32),
    }
    logger.info(
        "Trained Multi-View CBOW(ordering=%s, d=%d, w=%d, seed=%d, epochs=%d) -> shape %s",
        ordering,
        d,
        window,
        seed,
        epochs,
        out["mean"].shape,
    )
    return out


def _run_batch_cbow_jobs(
    dataset: FoodDataset,
    jobs: list[tuple[str, int, int, int]],
    epochs: int,
    save_cache: bool,
    max_threads: int = 8,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Execute a batch of (ordering, d, w, seed) CBOW jobs with thread-level view parallelism."""
    results: dict[tuple[str, str, int], np.ndarray] = {}
    pending_jobs: list[tuple[str, int, int, int]] = []

    for ordering, d, w, seed in jobs:
        cached = _try_load_cached_cbow(ordering, d, w, seed, dataset.food_ids)
        if cached is not None:
            for pool_name, emb in cached.items():
                results[("CBOW", f"{ordering}_d{d}_w{w}_{pool_name}", seed)] = emb
            logger.info("Loaded cached CBOW(%s, d=%d, w=%d, seed=%d)", ordering, d, w, seed)
        else:
            pending_jobs.append((ordering, d, w, seed))

    if not pending_jobs:
        return results

    # Pre-build view sequences once per unique (ordering, seq_seed) on main thread
    seq_cache: dict[tuple[str, int], list[list[list[str]]]] = {}
    for ordering, _, _, seed in pending_jobs:
        seq_key = (ordering, seed if ordering == "random_order" else 0)
        if seq_key not in seq_cache:
            seq_cache[seq_key] = build_view_sequences(dataset, ordering=ordering, seed=seed)

    comp_ids = dataset.compound_ids
    taste_probs = dataset.taste_probs
    counts = np.asarray(dataset.presence_csr.sum(axis=1)).ravel().astype(np.float32)

    # Dispatch all individual (job, view_t) tasks across ThreadPoolExecutor (each Word2Vec has workers=1!)
    job_views: dict[tuple[str, int, int, int], list] = {job: [None] * 4 for job in pending_jobs}
    total_views = len(pending_jobs) * 4
    done_views = 0

    logger.info(
        "Dispatching %d CBOW jobs (%d independent deterministic views) across %d threads...",
        len(pending_jobs),
        total_views,
        max_threads,
    )

    with ThreadPoolExecutor(max_workers=max_threads) as ex:
        fut_map = {}
        for job in pending_jobs:
            ordering, d, w, seed = job
            seq_key = (ordering, seed if ordering == "random_order" else 0)
            views = seq_cache[seq_key]
            for t in range(4):
                fut = ex.submit(
                    _train_single_view_word2vec,
                    views[t],
                    comp_ids,
                    dataset.presence_csr,
                    taste_probs[:, t].astype(np.float32),
                    counts,
                    d,
                    w,
                    epochs,
                    10,
                    seed * 10 + t,
                )
                fut_map[fut] = (job, t)

        for fut in as_completed(fut_map):
            job, t = fut_map[fut]
            job_views[job][t] = fut.result()
            done_views += 1

            # As soon as all 4 views for a job finish, assemble, save cache, and free intermediates
            if all(v is not None for v in job_views[job]):
                ordering, d, w, seed = job
                v_res = job_views.pop(job)
                pooled = {
                    "sum": np.concatenate([v_res[k][0] for k in range(4)], axis=1).astype(np.float32),
                    "mean": np.concatenate([v_res[k][1] for k in range(4)], axis=1).astype(np.float32),
                    "taste_weighted": np.concatenate([v_res[k][2] for k in range(4)], axis=1).astype(np.float32),
                }
                for pool_name, emb in pooled.items():
                    variant = f"{ordering}_d{d}_w{w}_{pool_name}"
                    results[("CBOW", variant, seed)] = emb
                    if save_cache:
                        save_food_embedding(f"CBOW__{variant}__seed{seed}", emb, dataset.food_ids)
                logger.info(
                    "[%d/%d views] Finished & cached CBOW(%s, d=%d, w=%d, seed=%d)",
                    done_views,
                    total_views,
                    ordering,
                    d,
                    w,
                    seed,
                )

    return results


def run_cbow_grid_and_ablations(
    dataset: FoodDataset,
    dims: Iterable[int] = (50, 100, 150),
    windows: Iterable[int] = (2, 5, 7, 10),
    ablation_seeds: Iterable[int] = DEFAULT_SEEDS,
    epochs: int = 20,
    save_cache: bool = True,
    max_threads: int = 10,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Run the full CBOW (d, w) grid + ordering/pooling ablations across 5 seeds."""
    set_global_seed(42)

    # Stage 1: Full (d, w) hyperparameter grid for taste_ranked at seed=42
    grid_jobs = [("taste_ranked", int(d), int(w), 42) for d in dims for w in windows]
    results = _run_batch_cbow_jobs(
        dataset, grid_jobs, epochs=epochs, save_cache=save_cache, max_threads=max_threads
    )

    # Identify best (d, w) from grid using unsupervised LOO retrieval MAP on mean pooling
    from food_embeddings.evaluation import evaluate_retrieval

    best_dw = (50, 7)
    best_map = -1.0
    for d in dims:
        for w in windows:
            emb = results[("CBOW", f"taste_ranked_d{d}_w{w}_mean", 42)]
            ret = evaluate_retrieval(emb, dataset.y_true)
            logger.info("CBOW grid (d=%d, w=%d, mean) LOO MAP=%.4f, P@5=%.4f", d, w, ret["map"], ret["p_at_5"])
            if ret["map"] > best_map:
                best_map = ret["map"]
                best_dw = (int(d), int(w))

    ablation_configs = [(50, 7)]
    if best_dw != (50, 7):
        ablation_configs.append(best_dw)
    logger.info("CBOW ablation configs (default + best grid): %s (best MAP=%.4f)", ablation_configs, best_map)

    # Stage 2: Ordering ablations across 5 seeds (42..46)
    ablation_jobs: list[tuple[str, int, int, int]] = []
    for d, w in ablation_configs:
        for ordering in ("taste_ranked", "random_order", "fixed_order"):
            for seed in ablation_seeds:
                if ordering == "taste_ranked" and int(seed) == 42:
                    continue
                ablation_jobs.append((ordering, d, w, int(seed)))

    ablation_res = _run_batch_cbow_jobs(
        dataset, ablation_jobs, epochs=epochs, save_cache=save_cache, max_threads=max_threads
    )
    results.update(ablation_res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Multi-View CBOW experiments.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=10)
    parser.add_argument("--dims", type=int, nargs="+", default=None)
    parser.add_argument("--windows", type=int, nargs="+", default=None)
    parser.add_argument("--orderings", nargs="+", default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--grid-only", action="store_true")
    args = parser.parse_args()
    setup_logging()
    ds = load_dataset()
    if args.orderings or args.dims or args.windows or args.seeds:
        dims = args.dims or [50, 100, 150]
        windows = args.windows or [2, 5, 7, 10]
        orderings = args.orderings or ["taste_ranked"]
        seeds = args.seeds or [args.seed]
        jobs = [(o, d, w, s) for o in orderings for d in dims for w in windows for s in seeds]
        _run_batch_cbow_jobs(ds, jobs, epochs=args.epochs, save_cache=True, max_threads=args.threads)
        return
    run_cbow_grid_and_ablations(ds, epochs=args.epochs, save_cache=True, max_threads=args.threads)


if __name__ == "__main__":
    main()
