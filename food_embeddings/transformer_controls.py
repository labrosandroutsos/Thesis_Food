"""Option A Block 2: Family 3b Non-Taste Controls (MVC-Random4V, MVC-PhysChem4V)
and Truncation-Length Sweep K in {32, 64, 128, 256} on primary ungated MVC-TasteFormer (256D).

Strictly isolated under `results/option_a/`. Reuses cached K=64 primary ungated embeddings read-only.
"""

from __future__ import annotations

import logging
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
import torch

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import PROBES_COLUMNS, evaluate_probes, evaluate_retrieval
from food_embeddings.diagnostics import (
    _partition_size_and_purity_stats,
    _spectral_cosine_partition,
)
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_DIR,
    OPT_A_EMBEDDINGS_DIR,
    OPT_A_EVAL_PARTS_DIR,
    load_opt_a_embedding,
    save_opt_a_embedding,
)
from food_embeddings.idf_and_transformer import train_mvc_tasteformer_v2
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE3_DIR,
    compute_physchem_4simplex,
    compute_random_4simplex,
    load_phase3_embedding,
)
from food_embeddings.bayesian_stats_and_ami import nadeau_bengio_and_bayesian_test
from food_embeddings.utils import DEFAULT_SEEDS, get_device

logger = logging.getLogger(__name__)

KSWEEP_SEEDS = (42, 43, 44)


def _dataset_with_custom_simplex(dataset: FoodDataset, simplex_4: np.ndarray) -> FoodDataset:
    """Return a shallow FoodDataset view replacing taste_probs with a custom 4-simplex."""
    return FoodDataset(
        food_ids=dataset.food_ids,
        food_names_raw=dataset.food_names_raw,
        categories=dataset.categories,
        label_names=dataset.label_names,
        y_true=dataset.y_true,
        compound_ids=dataset.compound_ids,
        compound_names=dataset.compound_names,
        parent_smiles=dataset.parent_smiles,
        taste_probs=np.asarray(simplex_4, dtype=np.float32),
        presence_csr=dataset.presence_csr,
        food_compounds=dataset.food_compounds,
    )


def train_all_mvc_controls_and_ksweep(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    control_seeds: tuple[int, ...] = DEFAULT_SEEDS,
    ksweep_seeds: tuple[int, ...] = KSWEEP_SEEDS,
    epochs: int = 100,
    batch_size: int = 64,
    cache_dir: Path = OPT_A_EMBEDDINGS_DIR,
) -> list[tuple[str, str, int, Path, float]]:
    """Train/load MVC_Random4V_d256 (5 seeds), MVC_PhysChem4V_d256 (5 seeds), and K in {32,128,256} (3 seeds)."""
    dev = get_device(prefer_gpu=True)
    Q_physchem = compute_physchem_4simplex(dataset.parent_smiles)
    ds_physchem = _dataset_with_custom_simplex(dataset, Q_physchem)

    trained_records: list[tuple[str, str, int, Path, float]] = []

    def _run_or_load(var_name: str, ds_use: FoodDataset, K: int, seed: int) -> None:
        stem = f"Transformer__{var_name}__seed{seed}"
        emb_path = cache_dir / f"{stem}.npz"
        if emb_path.exists():
            data = np.load(emb_path, allow_pickle=True)
            dt = float(data["meta_train_time_s"]) if "meta_train_time_s" in data else float("nan")
            trained_records.append(("Transformer", var_name, seed, emb_path, dt))
            logger.info("Loaded cached %s (train_time=%.2fs)", stem, dt)
            return

        logger.info("Training %s (K=%d, seed=%d, epochs=%d) on %s...", var_name, K, seed, epochs, dev)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = train_mvc_tasteformer_v2(
            dataset=ds_use,
            mol_embeddings=molformer_emb,
            idf=idf,
            idf_z=idf_z,
            K=K,
            d_h=64,
            use_gate=False,
            p_drop=0.20,
            tau=0.1,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
            device=dev,
        )
        if dev == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        save_opt_a_embedding(
            stem,
            res.embeddings,
            dataset.food_ids,
            meta={
                "K": K,
                "final_loss": res.final_loss,
                "learned_scales": res.learned_scales,
                "train_time_s": dt,
            },
            cache_dir=cache_dir,
        )
        trained_records.append(("Transformer", var_name, seed, emb_path, dt))
        logger.info("Finished %s seed=%d | loss=%.4f | time=%.2fs", var_name, seed, res.final_loss, dt)

    # 4.1 Matched Non-Taste Controls (5 seeds each, K=64)
    for s in control_seeds:
        R_s = compute_random_4simplex(dataset.n_compounds, seed=s)
        ds_rand = _dataset_with_custom_simplex(dataset, R_s)
        _run_or_load("MVC_Random4V_d256", ds_rand, K=64, seed=s)

    for s in control_seeds:
        _run_or_load("MVC_PhysChem4V_d256", ds_physchem, K=64, seed=s)

    # 4.2 Truncation-Length Sweep K in {32, 128, 256} (3 seeds each; K=64 reused read-only)
    for K in (32, 128, 256):
        var_k = f"MVC_Primary_K{K}_d256"
        for s in ksweep_seeds:
            _run_or_load(var_k, dataset, K=K, seed=s)

    return trained_records


def _eval_mvc_control_worker(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
    train_time_s: float,
    K_val: int,
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
    checkpoint_path: str,
) -> tuple[list[dict], dict]:
    cp = Path(checkpoint_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            cached = pickle.load(fh)
        return cached["probes"], cached["summary"]

    data = np.load(emb_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)
    fids = [str(x) for x in data["food_ids"].tolist()]
    assert fids == expected_food_ids

    p_rows = evaluate_probes(X, y_true, fam, var, seed, n_classes, n_splits=3, n_repeats=10, cv_random_state=42)
    df_p = pd.DataFrame(p_rows)
    lr = df_p[df_p["probe_type"] == "logreg"]
    knn5 = df_p[df_p["probe_type"] == "knn_cosine_k5"]
    ret = evaluate_retrieval(X, y_true)
    yp30 = _spectral_cosine_partition(X, k=30)
    cstats = _partition_size_and_purity_stats(y_true, yp30, n_classes)

    summary = {
        "model_family": fam,
        "variant": var,
        "model_key": f"{fam}::{var}",
        "K": int(K_val),
        "seed": int(seed),
        "train_time_s": float(train_time_s),
        "logreg_macro_f1": float(lr["macro_f1"].mean()),
        "logreg_weighted_f1": float(lr["weighted_f1"].mean()),
        "logreg_top3_acc": float(lr["top3_acc"].mean()),
        "knn_cosine_k5_macro_f1": float(knn5["macro_f1"].mean()),
        "loo_p_at_5": float(ret["p_at_5"]),
        "loo_r_at_10": float(ret["r_at_10"]),
        "loo_map": float(ret["map"]),
        "spectral_k30_ari": cstats["ari"],
        "spectral_k30_ami": cstats["ami"],
        "spectral_k30_nmi": cstats["nmi"],
        "spectral_k30_mapped_macro_f1": cstats["mapped_macro_f1"],
        "cluster_entropy_H_C": cstats["cluster_entropy_H_C"],
        "max_cluster_size": cstats["max_size"],
        "n_clusters_le3": cstats["n_clusters_le3"],
        "n_matched_classes_f1_gt_0": cstats["n_matched_classes_f1_gt_0"],
    }

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"probes": p_rows, "summary": summary}, fh)
    tmp.replace(cp)
    return p_rows, summary


def run_mvc_controls_and_ksweep_suite(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    n_workers: int = 12,
    epochs: int = 100,
    out_summary_csv: Path = OPT_A_DIR / "mvc_controls_summary.csv",
    out_stats_csv: Path = OPT_A_DIR / "mvc_controls_stats.csv",
    out_probes_csv: Path = OPT_A_DIR / "probes_mvc_controls.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train, evaluate, and run Nadeau-Bengio stats for MVC non-taste controls & K-sweep."""
    records = train_all_mvc_controls_and_ksweep(
        dataset, molformer_emb, idf, idf_z, epochs=epochs
    )

    # Also include cached K=64 primary ungated reference (read-only from Phase 2.5 cache)
    eval_items: list[tuple[str, str, int, Path, float, int]] = []
    for fam, var, seed, emb_p, dt in records:
        if "_K32_" in var:
            k_v = 32
        elif "_K128_" in var:
            k_v = 128
        elif "_K256_" in var:
            k_v = 256
        else:
            k_v = 64
        eval_items.append((fam, var, seed, emb_p, dt, k_v))

    for s in DEFAULT_SEEDS:
        p25_path = PHASE2_5_EMBEDDINGS_DIR / f"Transformer__MVC_TasteFormer_v2_NoGate_d256__seed{s}.npz"
        assert p25_path.exists(), f"Missing cached Phase 2.5 primary ungated seed {s}"
        eval_items.append(("Transformer", "MVC_TasteFormer_v2_NoGate_d256", s, p25_path, 42.056, 64))

    p_all: list[dict] = []
    s_all: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), len(eval_items))) as ex:
        futs = {}
        for fam, var, seed, emb_p, dt, k_v in eval_items:
            cp = OPT_A_EVAL_PARTS_DIR / f"mvc_ctrl__{var}__seed{seed}.pkl"
            futs[
                ex.submit(
                    _eval_mvc_control_worker,
                    fam, var, seed, str(emb_p), dt, k_v,
                    dataset.food_ids, dataset.y_true, dataset.n_classes, str(cp),
                )
            ] = f"{var}__seed{seed}"
        for fut in as_completed(futs):
            pr, sr = fut.result()
            p_all.extend(pr)
            s_all.append(sr)
            logger.info(
                "Evaluated %s | LogReg=%.4f | kNN5=%.4f | AMI=%.4f | H(C)=%.3f",
                futs[fut], sr["logreg_macro_f1"], sr["knn_cosine_k5_macro_f1"],
                sr["spectral_k30_ami"], sr["cluster_entropy_H_C"],
            )

    df_probes = pd.DataFrame(p_all, columns=PROBES_COLUMNS)
    df_probes.to_csv(out_probes_csv, index=False)

    df_s_raw = pd.DataFrame(s_all)
    df_sum = (
        df_s_raw.groupby(["model_family", "variant", "model_key", "K"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            train_time_s_mean=("train_time_s", "mean"),
            logreg_macro_f1=("logreg_macro_f1", "mean"),
            logreg_macro_f1_std=("logreg_macro_f1", "std"),
            logreg_weighted_f1=("logreg_weighted_f1", "mean"),
            logreg_top3_acc=("logreg_top3_acc", "mean"),
            knn_cosine_k5_macro_f1=("knn_cosine_k5_macro_f1", "mean"),
            knn_cosine_k5_macro_f1_std=("knn_cosine_k5_macro_f1", "std"),
            loo_p_at_5=("loo_p_at_5", "mean"),
            loo_r_at_10=("loo_r_at_10", "mean"),
            loo_map=("loo_map", "mean"),
            spectral_k30_ari=("spectral_k30_ari", "mean"),
            spectral_k30_ami=("spectral_k30_ami", "mean"),
            spectral_k30_nmi=("spectral_k30_nmi", "mean"),
            spectral_k30_mapped_macro_f1=("spectral_k30_mapped_macro_f1", "mean"),
            cluster_entropy_H_C=("cluster_entropy_H_C", "mean"),
            max_cluster_size=("max_cluster_size", "mean"),
            n_clusters_le3=("n_clusters_le3", "mean"),
            n_matched_classes_f1_gt_0=("n_matched_classes_f1_gt_0", "mean"),
        )
        .sort_values(["K", "logreg_macro_f1"], ascending=[True, False])
        .reset_index(drop=True)
    )
    df_sum.to_csv(out_summary_csv, index=False)

    # Exact Nadeau-Bengio & Benavoli Bayesian correlated t-test (ROPE = +-0.01 and +-0.005)
    df_probes["model_key"] = df_probes["model_family"] + "::" + df_probes["variant"]
    anchor = "Transformer::MVC_TasteFormer_v2_NoGate_d256"
    contenders = [
        "Transformer::MVC_Random4V_d256",
        "Transformer::MVC_PhysChem4V_d256",
        "Transformer::MVC_Primary_K32_d256",
        "Transformer::MVC_Primary_K128_d256",
        "Transformer::MVC_Primary_K256_d256",
    ]
    stat_rows = []
    for probe_type in ("logreg", "knn_cosine_k5"):
        piv = (
            df_probes[df_probes["probe_type"] == probe_type]
            .groupby(["fold_id", "model_key"])["macro_f1"]
            .mean()
            .unstack("model_key")
        )
        for cont in contenders:
            if cont not in piv.columns:
                continue
            res = nadeau_bengio_and_bayesian_test(
                piv[anchor].to_numpy(dtype=np.float64),
                piv[cont].to_numpy(dtype=np.float64),
                test_train_ratio=0.5,
                ropes=(0.01, 0.005),
            )
            r01 = res["bayesian"]["rope_0.010"]
            r005 = res["bayesian"]["rope_0.005"]
            stat_rows.append(
                {
                    "probe_type": probe_type,
                    "metric": "macro_f1",
                    "model_A": anchor,
                    "model_B": cont,
                    "mean_A": res["mean_a"],
                    "mean_B": res["mean_b"],
                    "diff_A_minus_B": res["mean_diff_a_minus_b"],
                    "se_nb": res["se_nb"],
                    "t_nb": res["t_nb"],
                    "df": res["df"],
                    "p_nb": res["p_nb"],
                    "p_A_gt_B_rope01": r01["p_a_gt_b"],
                    "p_ROPE_rope01": r01["p_rope"],
                    "p_B_gt_A_rope01": r01["p_b_gt_a"],
                    "p_A_gt_B_rope005": r005["p_a_gt_b"],
                    "p_ROPE_rope005": r005["p_rope"],
                    "p_B_gt_A_rope005": r005["p_b_gt_a"],
                }
            )
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(out_stats_csv, index=False)
    logger.info("Saved MVC controls summary (%d rows) & stats (%d rows).", len(df_sum), len(df_stats))
    return df_sum, df_stats
