"""KBS Closing Pass Block 2: NMF Convergence Diagnostic & Strictly Inductive CV Completion.

Strictly isolated under `results/kbs_closing/`. Zero FlavorDB2 label leakage and zero
test-food leakage during representation fitting, IDF calculation, graph propagation,
or contrastive training.

Implements:
1. NMF convergence & transform diagnostic (455-food inductive vs 683-food transductive
   at max_iter in {500, 1000} across folds 0..4).
2. Full 30-fold strictly inductive CV (3x10 Stratified, seed=42) for:
   - BipartiteGraph::LightGCN_2Hop_d100
   - RDKit2D::RDKit2D_IDFTastePool_PCA100
   - Baseline::CG_Soft2_Taste_TFIDF_SVD_d75
3. 3-repeat (9-fold, folds 0..8) strictly inductive CV for heavy models:
   - Transformer::MVC_TasteFormer_v2_NoGate_d256 (GPU, seed=42, strictly 455 train foods in InfoNCE)
   - Baseline::Taste_TFIDF_NMF_d75 (CPU, 3 workers, max_iter=300)
"""

from __future__ import annotations

import logging
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import NMF, PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import _fit_predict_logreg_fold, _safe_top3_accuracy
from food_embeddings.fingerprints_and_sparse4v import build_sparse_4view_block_matrix
from food_embeddings.confidence_gating import (
    KBS_CACHE_DIR,
    KBS_DIR,
    compute_confidence_gated_weights,
    ensure_kbs_dirs,
)
from food_embeddings.nmf_rdkit_graph import OPT_A_DIR
from food_embeddings.inductive_and_panels import (
    _eval_inductive_pair,
    _mol_4view_pool_f32,
    compute_inductive_fold_idf,
)
from food_embeddings.idf_and_transformer import (
    MVCTasteFormerV2,
    _symmetric_infonce_loss,
    build_idf_taste_topk_view_tensors,
    sample_dropped_view_inputs,
)
from food_embeddings.ablations_and_controls import PHASE3_DIR
from food_embeddings.utils import get_device, l2_normalize, set_global_seed

logger = logging.getLogger(__name__)

KBS_INDUCTIVE_CACHE = KBS_CACHE_DIR / "inductive"


# ---------------------------------------------------------------------------
# Section 4.1: NMF Convergence & Transform Diagnostic
# ---------------------------------------------------------------------------


def _nmf_diag_fold_worker(
    fold_id: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    presence_csr: sparse.csr_matrix,
    y_true: np.ndarray,
    n_classes: int,
    max_iter: int,
    cache_path: str,
) -> dict:
    cp = Path(cache_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            return pickle.load(fh)

    X_tr = presence_csr[tr_idx].tocsr()
    X_val = presence_csr[val_idx].tocsr()
    y_tr = y_true[tr_idx]
    y_val = y_true[val_idx]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
        X_tr_tf = tf.fit_transform(X_tr)
        X_val_tf = tf.transform(X_val)

        t0 = time.perf_counter()
        nmf = NMF(n_components=100, init="nndsvda", max_iter=max_iter, random_state=42)
        W_tr = nmf.fit_transform(X_tr_tf).astype(np.float32)
        W_val = nmf.transform(X_val_tf).astype(np.float32)
        dt = time.perf_counter() - t0

    frob_x = float(sparse.linalg.norm(X_tr_tf))
    metrics = _eval_inductive_pair(W_tr, W_val, y_tr, y_val, n_classes)

    row = {
        "regime": "inductive_455",
        "max_iter": int(max_iter),
        "fold_id": int(fold_id),
        "n_train_foods": int(len(tr_idx)),
        "n_val_foods": int(len(val_idx)),
        "n_iter_actual": int(nmf.n_iter_),
        "converged_before_max": bool(nmf.n_iter_ < max_iter),
        "reconstruction_err": float(nmf.reconstruction_err_),
        "norm_reconstruction_err": float(nmf.reconstruction_err_ / max(frob_x, 1e-12)),
        "train_W_zero_frac": float((W_tr == 0.0).mean()),
        "val_W_zero_frac": float((W_val == 0.0).mean()),
        "fit_transform_s": float(dt),
        "logreg_macro_f1": metrics["logreg_macro_f1"],
        "knn_cosine_k5_macro_f1": metrics["knn_cosine_k5_macro_f1"],
    }
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(row, fh)
    tmp.replace(cp)
    return row


def run_nmf_convergence_diagnostic(
    dataset: FoodDataset,
    n_folds: int = 5,
    max_iters: tuple[int, ...] = (500, 1000),
    n_workers: int = 5,
    cache_dir: Path = KBS_INDUCTIVE_CACHE,
    out_csv: Path = KBS_DIR / "nmf_inductive_diagnostic.csv",
) -> pd.DataFrame:
    """Compare transductive (683) vs inductive (455) NMF(100) across max_iter in {500, 1000}."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    splits = list(rskf.split(np.zeros(dataset.n_foods), dataset.y_true))[:n_folds]

    rows: list[dict] = []

    # 1. Transductive (683 foods) at max_iter=500 and 1000, evaluated on exact same folds 0..4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tf_all = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=True)
        X_all_tf = tf_all.fit_transform(dataset.presence_csr)
        frob_all = float(sparse.linalg.norm(X_all_tf))

        for mi in max_iters:
            cp_tr = cache_dir / f"nmf_trans_mi{mi}.pkl"
            if cp_tr.exists():
                with open(cp_tr, "rb") as fh:
                    tr_rows = pickle.load(fh)
            else:
                t0 = time.perf_counter()
                nmf = NMF(n_components=100, init="nndsvda", max_iter=mi, random_state=42)
                W_all = nmf.fit_transform(X_all_tf).astype(np.float32)
                dt = time.perf_counter() - t0
                tr_rows = []
                for fid, (tr_i, va_i) in enumerate(splits):
                    m = _eval_inductive_pair(
                        W_all[tr_i], W_all[va_i], dataset.y_true[tr_i], dataset.y_true[va_i], dataset.n_classes
                    )
                    tr_rows.append(
                        {
                            "regime": "transductive_683",
                            "max_iter": int(mi),
                            "fold_id": int(fid),
                            "n_train_foods": int(dataset.n_foods),
                            "n_val_foods": int(len(va_i)),
                            "n_iter_actual": int(nmf.n_iter_),
                            "converged_before_max": bool(nmf.n_iter_ < mi),
                            "reconstruction_err": float(nmf.reconstruction_err_),
                            "norm_reconstruction_err": float(nmf.reconstruction_err_ / max(frob_all, 1e-12)),
                            "train_W_zero_frac": float((W_all[tr_i] == 0.0).mean()),
                            "val_W_zero_frac": float((W_all[va_i] == 0.0).mean()),
                            "fit_transform_s": float(dt),
                            "logreg_macro_f1": m["logreg_macro_f1"],
                            "knn_cosine_k5_macro_f1": m["knn_cosine_k5_macro_f1"],
                        }
                    )
                with open(cp_tr, "wb") as fh:
                    pickle.dump(tr_rows, fh)
                logger.info(
                    "Transductive NMF(100, max_iter=%d): n_iter=%d, err=%.4f (norm=%.4f), zero_frac=%.3f, LogReg(f0-4)=%.4f",
                    mi, nmf.n_iter_, nmf.reconstruction_err_, nmf.reconstruction_err_ / frob_all,
                    float((W_all == 0.0).mean()), float(np.mean([r["logreg_macro_f1"] for r in tr_rows])),
                )
            rows.extend(tr_rows)

    # 2. Inductive (455 train foods) across folds 0..4 at max_iter=500 and 1000
    tasks = []
    for mi in max_iters:
        for fid, (tr_i, va_i) in enumerate(splits):
            cp = cache_dir / f"nmf_ind_mi{mi}_fold{fid:02d}.pkl"
            tasks.append((fid, tr_i, va_i, mi, str(cp)))

    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 5, len(tasks))) as ex:
        futs = [
            ex.submit(
                _nmf_diag_fold_worker,
                fid, tr_i, va_i, dataset.presence_csr, dataset.y_true, dataset.n_classes, mi, cp,
            )
            for fid, tr_i, va_i, mi, cp in tasks
        ]
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            logger.info(
                "Inductive NMF diag [mi=%d, fold=%d]: n_iter=%d, norm_err=%.4f, tr_zero=%.3f, val_zero=%.3f, LogReg=%.4f",
                r["max_iter"], r["fold_id"], r["n_iter_actual"], r["norm_reconstruction_err"],
                r["train_W_zero_frac"], r["val_W_zero_frac"], r["logreg_macro_f1"],
            )

    df = pd.DataFrame(rows).sort_values(["max_iter", "regime", "fold_id"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


# ---------------------------------------------------------------------------
# Section 4.2: Strictly Inductive Helpers (LightGCN, RDKit2D, CG_Soft2, MVC)
# ---------------------------------------------------------------------------


def fit_transform_inductive_lightgcn_fold(
    presence_csr: sparse.csr_matrix,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    n_components: int = 100,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly inductive LightGCN_2Hop_d100 (zero test-test edges, zero test IDF/degree leakage).

    Returns:
        E_lgcn_tr: (N_tr, D) float32 unit-norm
        E_lgcn_val: (N_val, D) float32 unit-norm
        svd_components: (D, V) float64
        idf_tr: (V,) float32
    """
    X_tr = presence_csr[tr_idx].tocsr().astype(np.float64)
    X_val = presence_csr[val_idx].tocsr().astype(np.float64)
    idf_tr = compute_inductive_fold_idf(presence_csr, tr_idx)
    idf_64 = idf_tr.astype(np.float64)

    # Training subgraph only
    W_tr = X_tr.multiply(idf_64).tocsr()
    d_f_tr = np.asarray(W_tr.sum(axis=1)).ravel()
    d_c_tr = np.asarray(W_tr.sum(axis=0)).ravel()

    inv_sqrt_df_tr = np.zeros_like(d_f_tr)
    inv_sqrt_df_tr[d_f_tr > 0] = 1.0 / np.sqrt(d_f_tr[d_f_tr > 0])
    inv_sqrt_dc_tr = np.zeros_like(d_c_tr)
    seen_c = d_c_tr > 0
    inv_sqrt_dc_tr[seen_c] = 1.0 / np.sqrt(d_c_tr[seen_c])

    A_tr = (
        sparse.diags(inv_sqrt_df_tr) @ W_tr @ sparse.diags(inv_sqrt_dc_tr)
    ).tocsr()

    eff_d = min(n_components, A_tr.shape[0] - 1, A_tr.shape[1] - 1)
    svd = TruncatedSVD(n_components=eff_d, random_state=random_state)
    E0_tr = l2_normalize(svd.fit_transform(A_tr).astype(np.float32))
    E_c1_tr = (A_tr.T @ E0_tr.astype(np.float64)).astype(np.float64)  # (V, D); 0 on unseen compounds
    E_f2_tr = (A_tr @ E_c1_tr).astype(np.float32)
    E_lgcn_tr = l2_normalize(0.5 * E0_tr + 0.5 * l2_normalize(E_f2_tr)).astype(np.float32)

    # Inductive test projection strictly via edges to training-seen compounds (d_c_tr > 0)
    W_val = X_val.multiply(idf_64 * seen_c.astype(np.float64)).tocsr()
    d_f_val = np.asarray(W_val.sum(axis=1)).ravel()
    inv_sqrt_df_val = np.zeros_like(d_f_val)
    inv_sqrt_df_val[d_f_val > 0] = 1.0 / np.sqrt(d_f_val[d_f_val > 0])

    A_val = (
        sparse.diags(inv_sqrt_df_val) @ W_val @ sparse.diags(inv_sqrt_dc_tr)
    ).tocsr()

    E0_val = l2_normalize(svd.transform(A_val).astype(np.float32))
    E_f2_val = (A_val @ E_c1_tr).astype(np.float32)
    E_lgcn_val = l2_normalize(0.5 * E0_val + 0.5 * l2_normalize(E_f2_val)).astype(np.float32)

    return E_lgcn_tr, E_lgcn_val, svd.components_.copy(), idf_tr


def compute_inductive_idf_and_z(
    presence_csr: sparse.csr_matrix,
    tr_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly inductive smooth IDF (median fallback) and standardized idf_z from tr_idx only."""
    X_tr = presence_csr[tr_idx].tocsr()
    N_tr = X_tr.shape[0]
    df_tr = np.asarray(X_tr.sum(axis=0)).ravel().astype(np.float64)
    idf_tr = np.log((float(N_tr) + 1.0) / (df_tr + 1.0)) + 1.0
    seen = df_tr > 0.0
    if np.any(seen):
        med = float(np.median(idf_tr[seen]))
        mu = float(idf_tr[seen].mean())
        sd = float(idf_tr[seen].std())
        if sd <= 1e-12:
            sd = 1.0
        idf_tr[~seen] = med
        idf_z_tr = (idf_tr - mu) / sd
    else:
        idf_z_tr = np.zeros_like(idf_tr)
    return idf_tr.astype(np.float32), idf_z_tr.astype(np.float32)


def train_mvc_inductive_fold(
    dataset: FoodDataset,
    mol_embeddings: np.ndarray,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    K: int = 64,
    d_h: int = 64,
    p_drop: float = 0.20,
    tau: float = 0.1,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: Optional[str] = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Train primary ungated MVC-TasteFormer (256D) strictly on `tr_idx` foods only (zero val leakage).

    - IDF and idf_z are computed exclusively from `dataset.presence_csr[tr_idx]`.
    - Only `tr_idx` foods enter the contrastive training loop / InfoNCE negative pool.
    - Frozen model embeds `tr_idx` and `val_idx` deterministically at inference.
    """
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    tr_idx = np.asarray(tr_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    N_tr = len(tr_idx)
    N_val = len(val_idx)
    V, d_mol = mol_embeddings.shape

    # 1. Strictly inductive IDF & idf_z from training foods only
    idf_tr, idf_z_tr = compute_inductive_idf_and_z(dataset.presence_csr, tr_idx)

    # 2. Top-K view tensors ranked solely using idf_tr * p_t(c)
    view_indices_all, view_pad_all = build_idf_taste_topk_view_tensors(dataset, idf_tr, K=K)

    tr_view_idx = view_indices_all[tr_idx]
    tr_view_pad = view_pad_all[tr_idx]
    val_view_idx = view_indices_all[val_idx]
    val_view_pad = view_pad_all[val_idx]
    tr_food_compounds = [dataset.food_compounds[int(i)] for i in tr_idx]

    # Lookup table on GPU
    comp_feats_np = np.concatenate(
        [
            mol_embeddings.astype(np.float32),
            dataset.taste_probs.astype(np.float32),
            idf_z_tr.astype(np.float32)[:, None],
        ],
        axis=1,
    )
    comp_feats_gpu = torch.from_numpy(comp_feats_np).to(dev)
    mol_emb_gpu = torch.from_numpy(mol_embeddings.astype(np.float32)).to(dev)
    idf_taste_w_gpu = torch.from_numpy(
        (idf_tr.astype(np.float32)[None, :] * dataset.taste_probs.astype(np.float32).T)
    ).to(dev)

    tr_idx_gpu = torch.from_numpy(tr_view_idx).to(dev)
    tr_pad_gpu = torch.from_numpy(tr_view_pad).to(dev)
    val_idx_gpu = torch.from_numpy(val_view_idx).to(dev)
    val_pad_gpu = torch.from_numpy(val_view_pad).to(dev)

    model = MVCTasteFormerV2(
        d_mol=d_mol,
        d_h=d_h,
        n_layers=2,
        n_heads=4,
        dropout=0.2,
        proj_dim=64,
        use_gate=False,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = np.random.default_rng(seed)

    view_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    final_loss = 0.0
    max_batch_size_seen = 0
    trained_local_ids: set[int] = set()

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    model.train()
    for _epoch in range(epochs):
        # Strictly permute local indices 0..N_tr-1 (455 train foods ONLY!)
        perm = rng.permutation(N_tr)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N_tr, batch_size):
            batch_local = perm[start : start + batch_size]
            if len(batch_local) < 2:
                continue
            max_batch_size_seen = max(max_batch_size_seen, len(batch_local))
            trained_local_ids.update(batch_local.tolist())
            b_t = torch.from_numpy(batch_local).to(dev, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            z_views = []
            for t in range(4):
                c_idx = tr_idx_gpu[b_t, t]
                pad_orig = tr_pad_gpu[b_t, t]
                pad_drop, _ = sample_dropped_view_inputs(
                    batch_indices=batch_local,
                    view_indices_batch=c_idx,
                    view_pad_batch=pad_orig,
                    view_id=t,
                    food_compounds_list=tr_food_compounds,
                    mol_emb_gpu=mol_emb_gpu,
                    idf_taste_w_gpu=idf_taste_w_gpu,
                    p_drop=p_drop,
                    compute_ctx=False,
                )
                vx = comp_feats_gpu[c_idx]
                _, z_t, _, _ = model.forward_view(vx, pad_drop, view_id=t, ctx_u=None)
                z_views.append(z_t)

            loss = sum(
                _symmetric_infonce_loss(z_views[i], z_views[j], tau=tau) for i, j in view_pairs
            ) / float(len(view_pairs))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        final_loss = epoch_loss / max(1, n_batches)

    # Deterministic inference on train and val subsets separately
    model.eval()

    def _embed_subset(v_idx_gpu: torch.Tensor, v_pad_gpu: torch.Tensor, n_rows: int) -> np.ndarray:
        out = np.zeros((n_rows, 4 * d_h), dtype=np.float32)
        with torch.no_grad():
            for st in range(0, n_rows, batch_size):
                ed = min(n_rows, st + batch_size)
                b_t = torch.arange(st, ed, device=dev, dtype=torch.long)
                h_blocks = []
                for t in range(4):
                    c_idx = v_idx_gpu[b_t, t]
                    pad_m = v_pad_gpu[b_t, t]
                    vx = comp_feats_gpu[c_idx]
                    h_t, _, _, _ = model.forward_view(vx, pad_m, view_id=t, ctx_u=None)
                    h_t_l2 = F.normalize(h_t, p=2, dim=-1, eps=1e-12)
                    h_blocks.append(h_t_l2.cpu().numpy())
                out[st:ed, :] = np.concatenate(h_blocks, axis=1)
        return out

    Z_tr = _embed_subset(tr_idx_gpu, tr_pad_gpu, N_tr)
    Z_val = _embed_subset(val_idx_gpu, val_pad_gpu, N_val)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    meta = {
        "n_train_foods_used": int(len(trained_local_ids)),
        "expected_n_train_foods": int(N_tr),
        "n_val_foods_excluded": int(N_val),
        "final_loss": float(final_loss),
        "train_time_s": float(dt),
    }
    assert meta["n_train_foods_used"] == N_tr, "Unexpected training food count!"
    return Z_tr, Z_val, meta


# ---------------------------------------------------------------------------
# Parallel Workers for Fast 30-Fold & 9-Fold Inductive Runs
# ---------------------------------------------------------------------------

_KBS_IND_CTX: dict = {}


def _init_kbs_fast_inductive_worker(
    presence_csr: sparse.csr_matrix,
    y_true: np.ndarray,
    n_classes: int,
    taste_probs: np.ndarray,
    w_soft2: np.ndarray,
    rdkit2d_npy_path: str,
) -> None:
    _KBS_IND_CTX["presence_csr"] = presence_csr
    _KBS_IND_CTX["y_true"] = y_true
    _KBS_IND_CTX["n_classes"] = n_classes
    _KBS_IND_CTX["taste_probs"] = taste_probs
    _KBS_IND_CTX["w_soft2"] = w_soft2
    _KBS_IND_CTX["rdkit2d"] = np.load(rdkit2d_npy_path, mmap_mode="r")


def _kbs_fast_inductive_fold_worker(
    fold_id: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    cache_path: str,
) -> list[dict]:
    cp = Path(cache_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            return pickle.load(fh)

    presence_csr = _KBS_IND_CTX["presence_csr"]
    y_true = _KBS_IND_CTX["y_true"]
    n_classes = _KBS_IND_CTX["n_classes"]
    taste_probs = _KBS_IND_CTX["taste_probs"]
    w_soft2 = _KBS_IND_CTX["w_soft2"]
    rdkit2d_raw = _KBS_IND_CTX["rdkit2d"]

    X_tr = presence_csr[tr_idx].tocsr()
    X_val = presence_csr[val_idx].tocsr()
    y_tr = y_true[tr_idx]
    y_val = y_true[val_idx]
    idf_tr = compute_inductive_fold_idf(presence_csr, tr_idx)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # 1. LightGCN_2Hop_d100 (strictly inductive bipartite subgraph)
        E_lg_tr, E_lg_val, _, _ = fit_transform_inductive_lightgcn_fold(
            presence_csr, tr_idx, val_idx, n_components=100, random_state=42
        )
        rows.append(
            {
                "fold_id": int(fold_id),
                "model_key": "BipartiteGraph::LightGCN_2Hop_d100",
                **_eval_inductive_pair(E_lg_tr, E_lg_val, y_tr, y_val, n_classes),
            }
        )

        # 2. RDKit2D_IDFTastePool_PCA100 (strictly train-seen compound z-scoring + train IDF + train PCA100)
        df_tr = np.asarray(X_tr.sum(axis=0)).ravel()
        seen_c = df_tr > 0
        r_mat = np.asarray(rdkit2d_raw, dtype=np.float32)
        mu_c = r_mat[seen_c].mean(axis=0)
        sd_c = r_mat[seen_c].std(axis=0)
        sd_c = np.where(sd_c > 1e-8, sd_c, 1.0)
        r_z = ((r_mat - mu_c) / sd_c).astype(np.float32)

        E_r_tr = _mol_4view_pool_f32(X_tr, r_z, taste_probs, idf_full=idf_tr)
        E_r_val = _mol_4view_pool_f32(X_val, r_z, taste_probs, idf_full=idf_tr)
        pca_r = PCA(n_components=100, whiten=False, random_state=42)
        Z_r_tr = pca_r.fit_transform(l2_normalize(E_r_tr).astype(np.float64)).astype(np.float32)
        Z_r_val = pca_r.transform(l2_normalize(E_r_val).astype(np.float64)).astype(np.float32)
        rows.append(
            {
                "fold_id": int(fold_id),
                "model_key": "RDKit2D::RDKit2D_IDFTastePool_PCA100",
                **_eval_inductive_pair(Z_r_tr, Z_r_val, y_tr, y_val, n_classes),
            }
        )

        # 3. CG_Soft2_Taste_TFIDF_SVD_d75 (strictly train IDF + 4-block SoftGate2 + SVD75)
        M_tr_cg, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, w_soft2)
        M_val_cg, _ = build_sparse_4view_block_matrix(X_val, idf_tr, w_soft2)
        svd_cg = TruncatedSVD(n_components=75, random_state=42)
        Z_cg_tr = svd_cg.fit_transform(M_tr_cg).astype(np.float32)
        Z_cg_val = svd_cg.transform(M_val_cg).astype(np.float32)
        rows.append(
            {
                "fold_id": int(fold_id),
                "model_key": "Baseline::CG_Soft2_Taste_TFIDF_SVD_d75",
                **_eval_inductive_pair(Z_cg_tr, Z_cg_val, y_tr, y_val, n_classes),
            }
        )

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(rows, fh)
    tmp.replace(cp)
    return rows


def _taste_nmf_fold_worker(
    fold_id: int,
    tr_idx: np.ndarray,
    val_idx: np.ndarray,
    presence_csr: sparse.csr_matrix,
    y_true: np.ndarray,
    n_classes: int,
    taste_probs: np.ndarray,
    max_iter: int,
    cache_path: str,
) -> dict:
    cp = Path(cache_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            return pickle.load(fh)

    X_tr = presence_csr[tr_idx].tocsr()
    X_val = presence_csr[val_idx].tocsr()
    y_tr = y_true[tr_idx]
    y_val = y_true[val_idx]
    idf_tr = compute_inductive_fold_idf(presence_csr, tr_idx)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        M_tr, _ = build_sparse_4view_block_matrix(X_tr, idf_tr, taste_probs)
        M_val, _ = build_sparse_4view_block_matrix(X_val, idf_tr, taste_probs)
        t0 = time.perf_counter()
        nmf = NMF(n_components=75, init="nndsvda", max_iter=max_iter, random_state=42)
        W_tr = nmf.fit_transform(M_tr).astype(np.float32)
        W_val = nmf.transform(M_val).astype(np.float32)
        dt = time.perf_counter() - t0

    m = _eval_inductive_pair(W_tr, W_val, y_tr, y_val, n_classes)
    row = {
        "fold_id": int(fold_id),
        "model_key": "Baseline::Taste_TFIDF_NMF_d75",
        "n_iter_actual": int(nmf.n_iter_),
        "fit_time_s": float(dt),
        **m,
    }
    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(row, fh)
    tmp.replace(cp)
    return row


def run_inductive_extended_suite(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    rdkit2d_path: Path,
    n_workers: int = 6,
    mvc_epochs: int = 100,
    taste_nmf_max_iter: int = 300,
    cache_dir: Path = KBS_INDUCTIVE_CACHE,
    out_summary_csv: Path = KBS_DIR / "inductive_extended_summary.csv",
    out_per_fold_csv: Path = KBS_DIR / "inductive_extended_per_fold.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run full 30-fold inductive CV (LightGCN, RDKit2D, CG_Soft2) + 9-fold inductive CV (MVC, Taste_NMF)."""
    ensure_kbs_dirs(KBS_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    splits = list(rskf.split(np.zeros(dataset.n_foods), dataset.y_true))
    w_soft2 = compute_confidence_gated_weights(dataset.taste_probs, "soft2")

    all_rows: list[dict] = []

    # 1. Full 30 folds for fast CPU models (LightGCN, RDKit2D, CG_Soft2_Taste_TFIDF_SVD_d75)
    eff_w = min(max(1, n_workers), 6, len(splits))
    logger.info("Running 30-fold strictly inductive CV (LightGCN, RDKit2D, CG_Soft2) across %d workers...", eff_w)
    with ProcessPoolExecutor(
        max_workers=eff_w,
        initializer=_init_kbs_fast_inductive_worker,
        initargs=(
            dataset.presence_csr,
            dataset.y_true,
            dataset.n_classes,
            dataset.taste_probs,
            w_soft2,
            str(rdkit2d_path),
        ),
    ) as ex:
        futs = {
            ex.submit(
                _kbs_fast_inductive_fold_worker,
                fid, tr_i, va_i, str(cache_dir / f"fast30_fold{fid:02d}.pkl"),
            ): fid
            for fid, (tr_i, va_i) in enumerate(splits)
        }
        done = 0
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 5 == 0 or done == len(splits):
                logger.info("Fast 30-fold inductive progress: %d / %d", done, len(splits))

    # 2. Strictly inductive MVC-TasteFormer (256D, seed=42) on 3 complete repeats (folds 0..8, GPU)
    dev = get_device(prefer_gpu=True)
    logger.info("Running 9-fold (3 repeats) strictly inductive MVC-TasteFormer (256D, seed=42) on %s...", dev)
    for fid in range(9):
        cp_mvc = cache_dir / f"mvc_ind_fold{fid:02d}.pkl"
        if cp_mvc.exists():
            with open(cp_mvc, "rb") as fh:
                r_mvc = pickle.load(fh)
            logger.info("Loaded cached inductive MVC fold %d (LogReg=%.4f, kNN5=%.4f)", fid, r_mvc["logreg_macro_f1"], r_mvc["knn_cosine_k5_macro_f1"])
        else:
            tr_i, va_i = splits[fid]
            Z_tr, Z_val, meta = train_mvc_inductive_fold(
                dataset=dataset,
                mol_embeddings=molformer_emb,
                tr_idx=tr_i,
                val_idx=va_i,
                K=64,
                d_h=64,
                p_drop=0.20,
                tau=0.1,
                epochs=mvc_epochs,
                batch_size=64,
                seed=42,
                device=dev,
            )
            m = _eval_inductive_pair(Z_tr, Z_val, dataset.y_true[tr_i], dataset.y_true[va_i], dataset.n_classes)
            r_mvc = {
                "fold_id": int(fid),
                "model_key": "Transformer::MVC_TasteFormer_v2_NoGate_d256",
                "fit_time_s": meta["train_time_s"],
                "n_train_foods_used": meta["n_train_foods_used"],
                **m,
            }
            tmp = cp_mvc.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump(r_mvc, fh)
            tmp.replace(cp_mvc)
            logger.info(
                "Inductive MVC fold %d/8 done in %.1fs | LogReg=%.4f | kNN5=%.4f",
                fid, meta["train_time_s"], m["logreg_macro_f1"], m["knn_cosine_k5_macro_f1"],
            )
        all_rows.append(r_mvc)

    # 3. Strictly inductive Taste_TFIDF_NMF_d75 on folds 0..8 (3 workers)
    logger.info("Running 9-fold strictly inductive Taste_TFIDF_NMF_d75 (max_iter=%d) across 3 workers...", taste_nmf_max_iter)
    with ProcessPoolExecutor(max_workers=3) as ex:
        futs = {
            ex.submit(
                _taste_nmf_fold_worker,
                fid, splits[fid][0], splits[fid][1], dataset.presence_csr,
                dataset.y_true, dataset.n_classes, dataset.taste_probs,
                taste_nmf_max_iter, str(cache_dir / f"taste_nmf75_fold{fid:02d}.pkl"),
            ): fid
            for fid in range(9)
        }
        for fut in as_completed(futs):
            r_nmf = fut.result()
            all_rows.append(r_nmf)
            logger.info(
                "Inductive Taste_TFIDF_NMF_d75 fold %d done (n_iter=%d, %.1fs) | LogReg=%.4f | kNN5=%.4f",
                r_nmf["fold_id"], r_nmf.get("n_iter_actual", -1), r_nmf.get("fit_time_s", -1.0),
                r_nmf["logreg_macro_f1"], r_nmf["knn_cosine_k5_macro_f1"],
            )

    df_pf = pd.DataFrame(all_rows).sort_values(["model_key", "fold_id"]).reset_index(drop=True)
    df_pf.to_csv(out_per_fold_csv, index=False)

    # Load transductive probes read-only across Phase 3, Option A, and KBS Block 1 for EXACT matched-fold comparison
    probe_dfs = []
    for p in (
        PHASE3_DIR / "probes_summary_all.csv",
        OPT_A_DIR / "probes_opt_a.csv",
        KBS_DIR / "probes_conf_gate.csv",
    ):
        if p.exists():
            d = pd.read_csv(p)
            d["model_key"] = d["model_family"].astype(str) + "::" + d["variant"].astype(str)
            probe_dfs.append(d)
    df_trans = pd.concat(probe_dfs, ignore_index=True)

    sum_rows: list[dict] = []
    for m_key, grp in df_pf.groupby("model_key"):
        fids_used = sorted(grp["fold_id"].unique().tolist())
        n_f = len(fids_used)

        # Match exact seed=42 for MVC_TasteFormer_v2_NoGate_d256 (apples-to-apples seed=42 on folds 0..8)
        sub_tr = df_trans[
            (df_trans["model_key"] == m_key) & (df_trans["fold_id"].isin(fids_used))
        ]
        if m_key == "Transformer::MVC_TasteFormer_v2_NoGate_d256":
            sub_tr = sub_tr[sub_tr["seed"] == 42]

        tr_lr = sub_tr[sub_tr["probe_type"] == "logreg"].groupby("fold_id")["macro_f1"].mean()
        tr_knn = sub_tr[sub_tr["probe_type"] == "knn_cosine_k5"].groupby("fold_id")["macro_f1"].mean()

        ind_lr_m = float(grp["logreg_macro_f1"].mean())
        ind_lr_s = float(grp["logreg_macro_f1"].std(ddof=1))
        ind_knn_m = float(grp["knn_cosine_k5_macro_f1"].mean())
        ind_knn_s = float(grp["knn_cosine_k5_macro_f1"].std(ddof=1))

        tr_lr_m = float(tr_lr.mean()) if len(tr_lr) else float("nan")
        tr_lr_s = float(tr_lr.std(ddof=1)) if len(tr_lr) > 1 else float("nan")
        tr_knn_m = float(tr_knn.mean()) if len(tr_knn) else float("nan")
        tr_knn_s = float(tr_knn.std(ddof=1)) if len(tr_knn) > 1 else float("nan")

        sum_rows.append(
            {
                "model_key": m_key,
                "n_folds": int(n_f),
                "folds_range": f"{min(fids_used)}..{max(fids_used)}",
                "ind_logreg_f1_mean": ind_lr_m,
                "ind_logreg_f1_std": ind_lr_s,
                "trans_logreg_f1_mean": tr_lr_m,
                "trans_logreg_f1_std": tr_lr_s,
                "delta_logreg_ind_minus_trans": ind_lr_m - tr_lr_m,
                "ind_knn5_f1_mean": ind_knn_m,
                "ind_knn5_f1_std": ind_knn_s,
                "trans_knn5_f1_mean": tr_knn_m,
                "trans_knn5_f1_std": tr_knn_s,
                "delta_knn5_ind_minus_trans": ind_knn_m - tr_knn_m,
            }
        )

    df_sum = pd.DataFrame(sum_rows).sort_values("ind_logreg_f1_mean", ascending=False).reset_index(drop=True)
    df_sum.to_csv(out_summary_csv, index=False)
    logger.info("Saved extended inductive CV summary (%d models) to %s", len(df_sum), out_summary_csv)
    return df_sum, df_pf
