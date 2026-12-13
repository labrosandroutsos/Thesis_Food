"""KBS Closing Pass Block 1: Applicability-Domain Confidence-Gated Taste Weighting.

Implements strictly under `results/kbs_closing/` (zero edits to prior phases):
1. Four unsupervised confidence gates on VirtuousMultiTaste probabilities p(c):
   - SoftGate1 (gamma=1): w_t = p_t * (1 - p_other) for t in {bitter, sweet, umami}; w_other = p_other
   - SoftGate2 (gamma=2): w_t = p_t * (1 - p_other)^2 for t in {bitter, sweet, umami}; w_other = p_other
   - EntGate:             w_t = p_t * (1 - H_4(p(c))) for t in {bitter, sweet, umami}; w_other = p_other
   - HardGate050:         w_t = p_t * I[p_t >= 0.50] for t in {bitter, sweet, umami}; w_other = p_other
2. Benchmarks across all 3 taste-informed families:
   - Sparse SVD (d=75 for all 4 gates + matched d=100 for SoftGate2 & HardGate050)
   - Frozen MoLFormer-XL (full 3072D for all 4 gates + PCA100 for SoftGate2 & HardGate050)
   - MVC-TasteFormer (256D, GPU, 3 seeds 42..44 for SoftGate2 & HardGate050 with empty-view safety)
3. Nadeau-Bengio & Benavoli Bayesian correlated t-tests vs. ungated counterparts.
4. Quantitative Biomarker Artifact Audit across the exact 16 representative foods (48 tastant pairs).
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
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import PROBES_COLUMNS, evaluate_probes, evaluate_retrieval
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_DIR,
    build_sparse_4view_block_matrix,
    evaluate_spectral_cosine_with_ami,
)
from food_embeddings.diagnostics import (
    PHASE2_REPRESENTATIVE_FOODS,
    _partition_size_and_purity_stats,
    _spectral_cosine_partition,
)
from food_embeddings.idf_and_transformer import (
    MVCTasteFormerV2,
    MVCTasteFormerV2Result,
    _symmetric_infonce_loss,
)
from food_embeddings.ablations_and_controls import PHASE3_DIR
from food_embeddings.bayesian_stats_and_ami import nadeau_bengio_and_bayesian_test
from food_embeddings.utils import RESULTS_DIR, TASTE_NAMES, get_device, l2_normalize, set_global_seed

logger = logging.getLogger(__name__)

# Strictly isolated KBS Closing Pass directories
KBS_DIR = RESULTS_DIR / "kbs_closing"
KBS_CACHE_DIR = KBS_DIR / "cache"
KBS_EMBEDDINGS_DIR = KBS_CACHE_DIR / "food_embeddings"
KBS_EVAL_PARTS_DIR = KBS_CACHE_DIR / "eval_parts"

CG_MVC_SEEDS = (42, 43, 44)


def ensure_kbs_dirs(base_dir: Path = KBS_DIR) -> None:
    for d in (
        base_dir,
        base_dir / "cache",
        base_dir / "cache" / "food_embeddings",
        base_dir / "cache" / "eval_parts",
        base_dir / "cache" / "inductive",
        base_dir / "cache" / "panels",
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_kbs_embedding(
    stem: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    meta: Optional[dict] = None,
    cache_dir: Path = KBS_EMBEDDINGS_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{stem}.npz"
    payload: dict = {
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "food_ids": np.asarray(food_ids, dtype=object),
    }
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(out, **payload)
    return out


def load_kbs_embedding(
    stem: str,
    cache_dir: Path = KBS_EMBEDDINGS_DIR,
) -> tuple[np.ndarray, list[str]]:
    data = np.load(cache_dir / f"{stem}.npz", allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]


# ---------------------------------------------------------------------------
# Section 3.1: Confidence-Gate Weight Functions
# ---------------------------------------------------------------------------


def compute_confidence_gated_weights(
    taste_probs: np.ndarray,
    gate_type: str,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute unsupervised confidence-gated taste weights W of shape (V, 4).

    Guarantees 0 <= w_t(c) <= p_t(c) for all compounds c and views t in {0, 1, 2, 3},
    preserving w_other(c) = p_other(c).
    """
    p = np.clip(np.asarray(taste_probs, dtype=np.float64), 0.0, 1.0)
    assert p.ndim == 2 and p.shape[1] == 4, f"Expected (V, 4), got {p.shape}"
    p_oth = p[:, 3]
    W = np.empty_like(p, dtype=np.float64)
    W[:, 3] = p_oth

    if gate_type == "soft1":
        g = np.clip(1.0 - p_oth, 0.0, 1.0)[:, None]
        W[:, :3] = p[:, :3] * g
    elif gate_type == "soft2":
        g = np.clip(1.0 - p_oth, 0.0, 1.0)[:, None] ** 2
        W[:, :3] = p[:, :3] * g
    elif gate_type == "ent":
        H4 = -np.sum(p * np.log(p + eps), axis=1) / np.log(4.0)
        g = np.clip(1.0 - H4, 0.0, 1.0)[:, None]
        W[:, :3] = p[:, :3] * g
    elif gate_type == "hard050":
        W[:, :3] = p[:, :3] * (p[:, :3] >= 0.50).astype(np.float64)
    else:
        raise ValueError(f"Unknown gate_type: {gate_type!r}")

    # Numerical safety: clamp strictly within [0, p]
    W = np.clip(W, 0.0, p)
    return W.astype(np.float32)


def audit_empty_views(presence_csr: sparse.csr_matrix, weights_4: np.ndarray) -> dict[str, dict[str, float]]:
    """Count foods with zero total weight in each taste view under `weights_4`."""
    X = presence_csr.astype(np.float64)
    W = np.asarray(weights_4, dtype=np.float64)
    N = X.shape[0]
    out: dict[str, dict[str, float]] = {}
    for t, t_name in enumerate(TASTE_NAMES):
        row_sum = np.asarray(X.multiply(W[:, t]).sum(axis=1)).ravel()
        n_empty = int((row_sum <= 1e-12).sum())
        out[t_name] = {
            "n_empty": n_empty,
            "pct_empty": 100.0 * n_empty / float(N),
            "n_nonempty": int(N - n_empty),
        }
    return out


# ---------------------------------------------------------------------------
# Section 3.2: Sparse SVD & Frozen MoLFormer Confidence-Gated Models
# ---------------------------------------------------------------------------


def build_conf_gated_sparse_and_mol_models(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = KBS_EMBEDDINGS_DIR,
) -> tuple[dict[tuple[str, str, int], np.ndarray], dict]:
    """Build all 6 Sparse SVD and 6 Frozen MoLFormer-XL confidence-gated embeddings."""
    X_bin = dataset.presence_csr.astype(np.float64)
    E_molf = np.asarray(molformer_emb, dtype=np.float32)
    idf_64 = np.asarray(idf, dtype=np.float64)

    outputs: dict[tuple[str, str, int], np.ndarray] = {}
    empty_audit_all: dict[str, dict] = {}

    gate_specs = (
        ("soft1", "CG_Soft1", (75,), False),
        ("soft2", "CG_Soft2", (75, 100), True),
        ("ent", "CG_Ent", (75,), False),
        ("hard050", "CG_Hard050", (75, 100), True),
    )

    for g_key, g_prefix, svd_dims, do_pca100 in gate_specs:
        W_gate = compute_confidence_gated_weights(dataset.taste_probs, g_key)
        e_aud = audit_empty_views(dataset.presence_csr, W_gate)
        empty_audit_all[g_key] = e_aud
        if g_key == "hard050":
            logger.info(
                "HardGate050 empty-view audit (N=%d): bitter=%d (%.2f%%), sweet=%d (%.2f%%), umami=%d (%.2f%%), other=%d (%.2f%%)",
                dataset.n_foods,
                e_aud["bitter"]["n_empty"], e_aud["bitter"]["pct_empty"],
                e_aud["sweet"]["n_empty"], e_aud["sweet"]["pct_empty"],
                e_aud["umami"]["n_empty"], e_aud["umami"]["pct_empty"],
                e_aud["other"]["n_empty"], e_aud["other"]["pct_empty"],
            )

        # 1. Sparse 4-block gated TF-IDF + SVD
        M_4v, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, W_gate)
        for d in svd_dims:
            var = f"{g_prefix}_Taste_TFIDF_SVD_d{d}"
            stem = f"Baseline__{var}__seed{seed}"
            if save_cache and (cache_dir / f"{stem}.npz").exists():
                Z, fids = load_kbs_embedding(stem, cache_dir=cache_dir)
                assert fids == dataset.food_ids
            else:
                eff_d = min(d, M_4v.shape[0] - 1, M_4v.shape[1] - 1)
                Z = TruncatedSVD(n_components=eff_d, random_state=seed).fit_transform(M_4v).astype(np.float32)
                assert np.isfinite(Z).all(), f"Non-finite SVD for {var}"
                if save_cache:
                    save_kbs_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
                logger.info("Built Baseline::%s shape=%s", var, Z.shape)
            outputs[("Baseline", var, seed)] = Z

        # 2. Frozen MoLFormer-XL 4-view gated pooling (empty-view safe!)
        var_m = f"{g_prefix}_MoLFormer_IDFTaste"
        stem_m = f"MolEncoder__{var_m}__seed{seed}"
        if save_cache and (cache_dir / f"{stem_m}.npz").exists():
            U_cat, fids = load_kbs_embedding(stem_m, cache_dir=cache_dir)
            assert fids == dataset.food_ids
        else:
            blocks = []
            for t in range(4):
                w_t = (idf_64 * W_gate[:, t].astype(np.float64)).astype(np.float32)
                W_t = X_bin.astype(np.float32).multiply(w_t).tocsr()
                denom = np.asarray(W_t.sum(axis=1)).ravel().astype(np.float32)
                U_t = np.zeros((dataset.n_foods, E_molf.shape[1]), dtype=np.float32)
                pos = denom > 1e-12
                if pos.any():
                    U_t[pos] = ((W_t[pos] @ E_molf) / denom[pos, None]).astype(np.float32)
                blocks.append(l2_normalize(U_t))
            U_cat = np.concatenate(blocks, axis=1).astype(np.float32)
            assert np.isfinite(U_cat).all(), f"Non-finite MoLFormer gated pooling for {var_m}"
            if save_cache:
                save_kbs_embedding(stem_m, U_cat, dataset.food_ids, cache_dir=cache_dir)
            logger.info("Built MolEncoder::%s shape=%s", var_m, U_cat.shape)
        outputs[("MolEncoder", var_m, seed)] = U_cat

        # 3. Optional PCA100 projection
        if do_pca100:
            var_p = f"{g_prefix}_MoLFormer_IDFTaste_PCA100"
            stem_p = f"MolEncoder__{var_p}__seed{seed}"
            if save_cache and (cache_dir / f"{stem_p}.npz").exists():
                Z_p, fids = load_kbs_embedding(stem_p, cache_dir=cache_dir)
                assert fids == dataset.food_ids
            else:
                U_l2 = l2_normalize(U_cat).astype(np.float64)
                eff_d = min(100, U_l2.shape[0] - 1, U_l2.shape[1])
                Z_p = PCA(n_components=eff_d, whiten=False, random_state=seed).fit_transform(U_l2).astype(np.float32)
                assert np.isfinite(Z_p).all(), f"Non-finite PCA100 for {var_p}"
                if save_cache:
                    save_kbs_embedding(stem_p, Z_p, dataset.food_ids, cache_dir=cache_dir)
                logger.info("Built MolEncoder::%s shape=%s", var_p, Z_p.shape)
            outputs[("MolEncoder", var_p, seed)] = Z_p

    return outputs, empty_audit_all


# ---------------------------------------------------------------------------
# Section 3.2 & 3.3: Confidence-Gated MVC-TasteFormer (256D) with Empty-View Safety
# ---------------------------------------------------------------------------


def build_conf_gated_topk_view_tensors(
    dataset: FoodDataset,
    idf: np.ndarray,
    weights_4: np.ndarray,
    K: int = 64,
    require_positive_weight: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-K compounds per (food, view) ranked descending by s_t(c) = idf(c) * w_t(c).

    When `require_positive_weight=True` (HardGate050), compounds with w_t(c) <= 0 are excluded
    from the candidate pool; if a food has 0 qualifying compounds in view t, its pad_mask row
    is all-True.
    """
    N = dataset.n_foods
    V = dataset.n_compounds
    idf_64 = np.asarray(idf, dtype=np.float64)
    W = np.asarray(weights_4, dtype=np.float64)

    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r

    global_ranks = []
    pos_masks = []
    for t in range(4):
        scores = idf_64 * W[:, t]
        order = np.lexsort((id_rank, -scores))
        rank_arr = np.empty(V, dtype=np.int32)
        rank_arr[order] = np.arange(V, dtype=np.int32)
        global_ranks.append(rank_arr)
        pos_masks.append(W[:, t] > 1e-12)

    indices = np.zeros((N, 4, K), dtype=np.int64)
    pad_mask = np.ones((N, 4, K), dtype=bool)

    for i, fc in enumerate(dataset.food_compounds):
        for t in range(4):
            sub_fc = fc[pos_masks[t][fc]] if require_positive_weight else fc
            m = min(len(sub_fc), K)
            if m == 0:
                continue
            ranks = global_ranks[t][sub_fc]
            if len(sub_fc) <= K:
                top_c = sub_fc[np.argsort(ranks)]
            else:
                part = np.argpartition(ranks, K)[:K]
                top_c = sub_fc[part[np.argsort(ranks[part])]]
            indices[i, t, :m] = top_c
            pad_mask[i, t, :m] = False

    return indices, pad_mask


def _safe_forward_view_with_empty(
    model: MVCTasteFormerV2,
    view_x: torch.Tensor,
    pad_mask: torch.Tensor,
    view_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MVCTasteFormerV2.forward_view safely when some rows are completely padded (empty view).

    Empty rows receive exact zero vectors for h_t, z_t, attn_weights and `nonempty_mask[b] == False`.
    """
    B, K, _ = view_x.shape
    device = view_x.device
    nonempty = ~pad_mask.all(dim=1)  # (B,)

    h_out = torch.zeros((B, model.d_h), device=device, dtype=torch.float32)
    z_out = torch.zeros((B, model.proj_head[-1].out_features), device=device, dtype=torch.float32)
    attn_out = torch.zeros((B, K), device=device, dtype=torch.float32)

    if nonempty.any():
        h_ne, z_ne, attn_ne, _ = model.forward_view(
            view_x[nonempty], pad_mask[nonempty], view_id=view_id, ctx_u=None
        )
        h_out[nonempty] = h_ne
        z_out[nonempty] = z_ne
        attn_out[nonempty] = attn_ne

    return h_out, z_out, attn_out, nonempty


def _dropout_pad_mask_safe(
    view_pad_batch: torch.Tensor,
    p_drop: float,
) -> torch.Tensor:
    """Apply independent token dropout (p_drop) on non-empty rows while preserving >=1 valid token.

    Genuinely empty rows (all-True pad_mask) remain all-True.
    """
    valid_orig = ~view_pad_batch  # (B, K)
    row_has_any = valid_orig.any(dim=1)  # (B,)
    keep = torch.rand_like(valid_orig, dtype=torch.float32) >= p_drop
    valid_after = valid_orig & keep

    # Safeguard only rows that originally had >= 1 valid token
    dropped_all = row_has_any & (~valid_after.any(dim=1))
    if dropped_all.any():
        first_valid = valid_orig.float().argmax(dim=1)
        r_ids = torch.nonzero(dropped_all, as_tuple=False).squeeze(-1)
        valid_after[r_ids, first_valid[r_ids]] = True

    return ~valid_after


def train_mvc_conf_gated(
    dataset: FoodDataset,
    mol_embeddings: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    weights_4: np.ndarray,
    require_positive_weight: bool = False,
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
) -> MVCTasteFormerV2Result:
    """Train primary ungated MVC-TasteFormer (256D) using confidence-gated weights `weights_4`.

    Matches exact primary ungated hyperparameters (`use_gate=False`, 2-layer 4-head Transformer,
    d_h=64, proj_dim=64, scaled-cosine PMA, tau=0.1, AdamW + CosineAnnealingLR).
    Empty food-view pairs (under HardGate050) are excluded from the InfoNCE pair loss and map
    to exact zero vectors at inference (zero NaNs).
    """
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    N = dataset.n_foods
    V, d_mol = mol_embeddings.shape

    view_indices, view_pad_masks = build_conf_gated_topk_view_tensors(
        dataset, idf, weights_4, K=K, require_positive_weight=require_positive_weight
    )

    # Token input: [e_mol(c) || w(c) (4) || idf_z(c) (1)]
    comp_feats_np = np.concatenate(
        [
            mol_embeddings.astype(np.float32),
            weights_4.astype(np.float32),
            idf_z.astype(np.float32)[:, None],
        ],
        axis=1,
    )
    comp_feats_gpu = torch.from_numpy(comp_feats_np).to(dev)
    view_idx_gpu = torch.from_numpy(view_indices).to(dev)
    view_pad_gpu = torch.from_numpy(view_pad_masks).to(dev)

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

    model.train()
    for _epoch in range(epochs):
        perm = rng.permutation(N)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            batch_np = perm[start : start + batch_size]
            if len(batch_np) < 2:
                continue
            b_t = torch.from_numpy(batch_np).to(dev, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            z_views = []
            ne_views = []
            for t in range(4):
                c_idx = view_idx_gpu[b_t, t]
                pad_orig = view_pad_gpu[b_t, t]
                pad_drop = _dropout_pad_mask_safe(pad_orig, p_drop=p_drop)
                vx = comp_feats_gpu[c_idx]
                _, z_t, _, ne_t = _safe_forward_view_with_empty(model, vx, pad_drop, view_id=t)
                z_views.append(z_t)
                ne_views.append(ne_t)

            pair_losses = []
            for i, j in view_pairs:
                both_ne = ne_views[i] & ne_views[j]
                if int(both_ne.sum().item()) >= 2:
                    pair_losses.append(_symmetric_infonce_loss(z_views[i][both_ne], z_views[j][both_ne], tau=tau))

            if not pair_losses:
                continue
            loss = torch.stack(pair_losses).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        final_loss = epoch_loss / max(1, n_batches)

    # Deterministic inference
    model.eval()
    all_h = np.zeros((N, 4 * d_h), dtype=np.float32)
    all_attn = np.zeros((N, 4, K), dtype=np.float32)
    all_gates = np.zeros((N, 4), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_t = torch.arange(start, end, device=dev, dtype=torch.long)
            h_blocks = []
            for t in range(4):
                c_idx = view_idx_gpu[b_t, t]
                pad_m = view_pad_gpu[b_t, t]
                vx = comp_feats_gpu[c_idx]
                h_t, _, attn_t, ne_t = _safe_forward_view_with_empty(model, vx, pad_m, view_id=t)
                h_t_l2 = torch.zeros_like(h_t)
                if ne_t.any():
                    h_t_l2[ne_t] = F.normalize(h_t[ne_t], p=2, dim=-1, eps=1e-12)
                h_blocks.append(h_t_l2.cpu().numpy())
                all_attn[start:end, t, :] = attn_t.cpu().numpy()
            all_h[start:end, :] = np.concatenate(h_blocks, axis=1)

    assert np.isfinite(all_h).all(), "Non-finite embeddings in train_mvc_conf_gated!"
    return MVCTasteFormerV2Result(
        embeddings=all_h,
        attention_weights=all_attn,
        gate_means=all_gates,
        view_indices=view_indices,
        view_pad_masks=view_pad_masks,
        learned_scales=model.get_scales().detach().cpu().numpy().astype(np.float32),
        final_loss=float(final_loss),
    )


def _extract_top_attended_rows(
    dataset: FoodDataset,
    res: MVCTasteFormerV2Result,
    idf: np.ndarray,
    weights_4: np.ndarray,
    model_variant: str,
    top_n: int = 5,
) -> list[dict]:
    """Extract top-N attended compounds across the exact 16 Phase 2 representative foods."""
    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    selected_indices = [fid_to_idx[f] for f in PHASE2_REPRESENTATIVE_FOODS if f in fid_to_idx]

    rows: list[dict] = []
    for f_idx in selected_indices:
        fid = dataset.food_ids[f_idx]
        cat = dataset.categories[f_idx]
        for t, t_name in enumerate(TASTE_NAMES):
            attn = res.attention_weights[f_idx, t]
            pad = res.view_pad_masks[f_idx, t]
            c_idx = res.view_indices[f_idx, t]
            valid_pos = np.flatnonzero(~pad)
            n_valid = len(valid_pos)
            if n_valid == 0:
                rows.append(
                    {
                        "model_variant": model_variant,
                        "food_id": fid,
                        "category": cat,
                        "taste_view": t_name,
                        "rank_in_view": 1,
                        "view_empty": True,
                        "n_valid_tokens": 0,
                        "compound_id": "",
                        "compound_name": "<EMPTY_VIEW>",
                        "parent_smiles": "",
                        "p_bitter": float("nan"),
                        "p_sweet": float("nan"),
                        "p_umami": float("nan"),
                        "p_other": float("nan"),
                        "p_target_view": float("nan"),
                        "w_target_view": float("nan"),
                        "idf": float("nan"),
                        "idf_x_w_score": float("nan"),
                        "attention_weight": 0.0,
                        "normalized_entropy": float("nan"),
                    }
                )
                continue

            valid_attn = attn[valid_pos].astype(np.float64)
            if n_valid > 1:
                h = float(-np.sum(valid_attn * np.log(np.clip(valid_attn, 1e-12, 1.0))))
                norm_h = float(h / np.log(float(n_valid)))
            else:
                norm_h = 0.0

            top_pos = valid_pos[np.argsort(-attn[valid_pos])[:top_n]]
            for rank_i, pos in enumerate(top_pos, start=1):
                cid_i = int(c_idx[pos])
                p = dataset.taste_probs[cid_i]
                w = weights_4[cid_i]
                idf_val = float(idf[cid_i])
                rows.append(
                    {
                        "model_variant": model_variant,
                        "food_id": fid,
                        "category": cat,
                        "taste_view": t_name,
                        "rank_in_view": int(rank_i),
                        "view_empty": False,
                        "n_valid_tokens": int(n_valid),
                        "compound_id": dataset.compound_ids[cid_i],
                        "compound_name": dataset.compound_names[cid_i],
                        "parent_smiles": dataset.parent_smiles[cid_i],
                        "p_bitter": float(p[0]),
                        "p_sweet": float(p[1]),
                        "p_umami": float(p[2]),
                        "p_other": float(p[3]),
                        "p_target_view": float(p[t]),
                        "w_target_view": float(w[t]),
                        "idf": idf_val,
                        "idf_x_w_score": float(idf_val * float(w[t])),
                        "attention_weight": float(attn[pos]),
                        "normalized_entropy": norm_h,
                    }
                )
    return rows


# ---------------------------------------------------------------------------
# Parallel Evaluator & Full Block 1 Runner
# ---------------------------------------------------------------------------


def _eval_kbs_cg_worker(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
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
    c_rows = evaluate_spectral_cosine_with_ami(X, y_true, fam, var, seed, n_classes, k_values=(30,))
    c30 = c_rows[0]
    yp30 = _spectral_cosine_partition(X, k=30)
    cstats = _partition_size_and_purity_stats(y_true, yp30, n_classes)

    summary = {
        "model_family": fam,
        "variant": var,
        "model_key": f"{fam}::{var}",
        "seed": int(seed),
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
        "spectral_k30_silhouette": float(c30["silhouette"]),
        "cluster_entropy_H_C": float(cstats["cluster_entropy_H_C"]),
    }

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"probes": p_rows, "summary": summary}, fh)
    tmp.replace(cp)
    return p_rows, summary


def run_conf_gate_suite(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    mvc_seeds: tuple[int, ...] = CG_MVC_SEEDS,
    epochs: int = 100,
    n_workers: int = 6,
    out_summary_csv: Path = KBS_DIR / "conf_gate_summary.csv",
    out_stats_csv: Path = KBS_DIR / "conf_gate_stats.csv",
    out_probes_csv: Path = KBS_DIR / "probes_conf_gate.csv",
    out_artifact_csv: Path = KBS_DIR / "biomarker_artifact_comparison.csv",
    out_attended_csv: Path = KBS_DIR / "top_attended_conf_gate.csv",
) -> dict[str, pd.DataFrame]:
    """Run complete Block 1: Sparse SVD, MoLFormer-XL, MVC-TasteFormer confidence gates + biomarker audit."""
    ensure_kbs_dirs(KBS_DIR)

    # 1. Build 6 Sparse SVD + 6 MoLFormer-XL gated embeddings
    cpu_dict, empty_audit_all = build_conf_gated_sparse_and_mol_models(
        dataset, molformer_emb, idf, seed=42, save_cache=True, cache_dir=KBS_EMBEDDINGS_DIR
    )
    model_keys: list[tuple[str, str, int]] = list(cpu_dict.keys())

    # 2. Train/load CG_Soft2_MVC_TasteFormer_d256 and CG_Hard050_MVC_TasteFormer_d256 (3 seeds each)
    dev = get_device(prefer_gpu=True)
    attended_rows: list[dict] = []

    mvc_gate_specs = (
        ("soft2", "CG_Soft2_MVC_TasteFormer_d256", False),
        ("hard050", "CG_Hard050_MVC_TasteFormer_d256", True),
    )

    for g_key, var_name, req_pos in mvc_gate_specs:
        W_gate = compute_confidence_gated_weights(dataset.taste_probs, g_key)
        for s in mvc_seeds:
            stem = f"Transformer__{var_name}__seed{s}"
            emb_path = KBS_EMBEDDINGS_DIR / f"{stem}.npz"
            attn_cache = KBS_CACHE_DIR / f"attn__{stem}.npz"
            need_attn = (s == 42)
            if emb_path.exists() and (not need_attn or attn_cache.exists()):
                logger.info("Loaded cached %s", stem)
                if need_attn:
                    ad = np.load(attn_cache, allow_pickle=True)
                    res_s = MVCTasteFormerV2Result(
                        embeddings=load_kbs_embedding(stem)[0],
                        attention_weights=ad["attention_weights"],
                        gate_means=ad["gate_means"],
                        view_indices=ad["view_indices"],
                        view_pad_masks=ad["view_pad_masks"],
                        learned_scales=ad["learned_scales"],
                        final_loss=float(ad["final_loss"]),
                    )
                    attended_rows.extend(_extract_top_attended_rows(dataset, res_s, idf, W_gate, var_name, top_n=5))
            else:
                logger.info("Training %s (seed=%d, epochs=%d, req_pos=%s) on %s...", var_name, s, epochs, req_pos, dev)
                if dev == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = train_mvc_conf_gated(
                    dataset=dataset,
                    mol_embeddings=molformer_emb,
                    idf=idf,
                    idf_z=idf_z,
                    weights_4=W_gate,
                    require_positive_weight=req_pos,
                    K=64,
                    d_h=64,
                    p_drop=0.20,
                    tau=0.1,
                    epochs=epochs,
                    batch_size=64,
                    seed=s,
                    device=dev,
                )
                if dev == "cuda":
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                save_kbs_embedding(
                    stem,
                    res.embeddings,
                    dataset.food_ids,
                    meta={"final_loss": res.final_loss, "learned_scales": res.learned_scales, "train_time_s": dt},
                    cache_dir=KBS_EMBEDDINGS_DIR,
                )
                logger.info("Finished %s seed=%d | loss=%.4f | time=%.2fs", var_name, s, res.final_loss, dt)
                if need_attn:
                    np.savez_compressed(
                        attn_cache,
                        attention_weights=res.attention_weights,
                        gate_means=res.gate_means,
                        view_indices=res.view_indices,
                        view_pad_masks=res.view_pad_masks,
                        learned_scales=res.learned_scales,
                        final_loss=np.asarray(res.final_loss),
                    )
                    attended_rows.extend(_extract_top_attended_rows(dataset, res, idf, W_gate, var_name, top_n=5))
            model_keys.append(("Transformer", var_name, s))

    # 3. Evaluate all 18 (fam, var, seed) runs in parallel
    p_all: list[dict] = []
    s_all: list[dict] = []
    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), 6, len(model_keys))) as ex:
        futs = {}
        for fam, var, seed in model_keys:
            stem = f"{fam}__{var}__seed{seed}"
            emb_p = KBS_EMBEDDINGS_DIR / f"{stem}.npz"
            cp = KBS_EVAL_PARTS_DIR / f"{stem}.pkl"
            futs[
                ex.submit(
                    _eval_kbs_cg_worker,
                    fam, var, seed, str(emb_p), dataset.food_ids,
                    dataset.y_true, dataset.n_classes, str(cp),
                )
            ] = stem
        for fut in as_completed(futs):
            pr, sr = fut.result()
            p_all.extend(pr)
            s_all.append(sr)
            logger.info(
                "Evaluated %s | LogReg=%.4f | kNN5=%.4f | AMI=%.4f",
                futs[fut], sr["logreg_macro_f1"], sr["knn_cosine_k5_macro_f1"], sr["spectral_k30_ami"],
            )

    df_p = pd.DataFrame(p_all, columns=PROBES_COLUMNS)
    df_s_raw = pd.DataFrame(s_all)
    df_s = (
        df_s_raw.groupby(["model_family", "variant", "model_key", "embedding_dim"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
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
            spectral_k30_silhouette=("spectral_k30_silhouette", "mean"),
            cluster_entropy_H_C=("cluster_entropy_H_C", "mean"),
        )
        .sort_values("logreg_macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    # Annotate HardGate050 empty-view counts in summary for transparency
    h_aud = empty_audit_all["hard050"]
    df_s["hard050_empty_bitter"] = int(h_aud["bitter"]["n_empty"])
    df_s["hard050_empty_sweet"] = int(h_aud["sweet"]["n_empty"])
    df_s["hard050_empty_umami"] = int(h_aud["umami"]["n_empty"])
    df_s["hard050_empty_other"] = int(h_aud["other"]["n_empty"])

    df_s.to_csv(out_summary_csv, index=False)
    df_p.to_csv(out_probes_csv, index=False)

    # 4. Nadeau-Bengio & Benavoli Bayesian correlated t-tests vs. ungated counterparts (read-only Phase 3 probes)
    df_p3 = pd.read_csv(PHASE3_DIR / "probes_summary_all.csv")
    df_comb = pd.concat([df_p3, df_p], ignore_index=True)
    df_comb["model_key"] = df_comb["model_family"].astype(str) + "::" + df_comb["variant"].astype(str)

    contrasts = [
        # Sparse SVD d=75 vs ungated TasteWeighted_TFIDF_SVD_d75
        ("Baseline::CG_Soft1_Taste_TFIDF_SVD_d75", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
        ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d75", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
        ("Baseline::CG_Ent_Taste_TFIDF_SVD_d75", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
        ("Baseline::CG_Hard050_Taste_TFIDF_SVD_d75", "Baseline::TasteWeighted_TFIDF_SVD_d75"),
        # Matched 100D Sparse SVD vs ungated TasteWeighted_TFIDF_SVD_d100
        ("Baseline::CG_Soft2_Taste_TFIDF_SVD_d100", "Baseline::TasteWeighted_TFIDF_SVD_d100"),
        ("Baseline::CG_Hard050_Taste_TFIDF_SVD_d100", "Baseline::TasteWeighted_TFIDF_SVD_d100"),
        # MoLFormer-XL full 3072D vs ungated MoLFormer_IDFTastePool
        ("MolEncoder::CG_Soft1_MoLFormer_IDFTaste", "MolEncoder::MoLFormer_IDFTastePool"),
        ("MolEncoder::CG_Soft2_MoLFormer_IDFTaste", "MolEncoder::MoLFormer_IDFTastePool"),
        ("MolEncoder::CG_Ent_MoLFormer_IDFTaste", "MolEncoder::MoLFormer_IDFTastePool"),
        ("MolEncoder::CG_Hard050_MoLFormer_IDFTaste", "MolEncoder::MoLFormer_IDFTastePool"),
        # MoLFormer-XL PCA100 vs ungated MoLFormer_IDFTastePool_PCA100
        ("MolEncoder::CG_Soft2_MoLFormer_IDFTaste_PCA100", "MolEncoder::MoLFormer_IDFTastePool_PCA100"),
        ("MolEncoder::CG_Hard050_MoLFormer_IDFTaste_PCA100", "MolEncoder::MoLFormer_IDFTastePool_PCA100"),
        # MVC-TasteFormer (256D) vs ungated primary MVC_TasteFormer_v2_NoGate_d256
        ("Transformer::CG_Soft2_MVC_TasteFormer_d256", "Transformer::MVC_TasteFormer_v2_NoGate_d256"),
        ("Transformer::CG_Hard050_MVC_TasteFormer_d256", "Transformer::MVC_TasteFormer_v2_NoGate_d256"),
    ]

    stat_rows: list[dict] = []
    for probe_type in ("logreg", "knn_cosine_k5"):
        sub = df_comb[df_comb["probe_type"] == probe_type]
        piv = sub.groupby(["fold_id", "model_key"])["macro_f1"].mean().unstack("model_key")
        for m_a, m_b in contrasts:
            if m_a not in piv.columns or m_b not in piv.columns:
                logger.warning("Skipping contrast %s vs %s (%s): missing column", m_a, m_b, probe_type)
                continue
            res = nadeau_bengio_and_bayesian_test(
                piv[m_a].to_numpy(dtype=np.float64),
                piv[m_b].to_numpy(dtype=np.float64),
                test_train_ratio=0.5,
                ropes=(0.01, 0.005),
            )
            r01 = res["bayesian"]["rope_0.010"]
            r005 = res["bayesian"]["rope_0.005"]
            stat_rows.append(
                {
                    "probe_type": probe_type,
                    "metric": "macro_f1",
                    "model_A": m_a,
                    "model_B": m_b,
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

    # 5. Quantitative Biomarker Artifact Audit (Primary Ungated vs CG_Soft2 vs CG_Hard050)
    df_att_cg = pd.DataFrame(attended_rows)
    df_att_cg.to_csv(out_attended_csv, index=False)

    df_prim = pd.read_csv(FINAL_REV_DIR / "top_attended_compounds_primary_nogate.csv")
    df_prim["model_variant"] = "MVC_TasteFormer_v2_NoGate_d256"
    df_prim["view_empty"] = False
    p_col_map = {"bitter": "p_bitter", "sweet": "p_sweet", "umami": "p_umami", "other": "p_other"}
    df_prim["p_target_view"] = [float(r[p_col_map[r["taste_view"]]]) for _, r in df_prim.iterrows()]

    df_all_bio = pd.concat(
        [
            df_prim[
                [
                    "model_variant", "food_id", "category", "taste_view", "rank_in_view",
                    "view_empty", "compound_id", "compound_name", "p_bitter", "p_sweet",
                    "p_umami", "p_other", "p_target_view", "idf", "attention_weight",
                ]
            ],
            df_att_cg[
                [
                    "model_variant", "food_id", "category", "taste_view", "rank_in_view",
                    "view_empty", "compound_id", "compound_name", "p_bitter", "p_sweet",
                    "p_umami", "p_other", "p_target_view", "idf", "attention_weight",
                ]
            ],
        ],
        ignore_index=True,
    )

    flagged_pairs = [
        ("Coffee", "sweet"),
        ("Ginger", "umami"),
        ("Apple", "umami"),
        ("Garlic", "umami"),
        ("Ginger", "bitter"),
        ("Banana", "bitter"),
        ("Chicken", "umami"),
    ]

    art_rows: list[dict] = []
    for m_var in (
        "MVC_TasteFormer_v2_NoGate_d256",
        "CG_Soft2_MVC_TasteFormer_d256",
        "CG_Hard050_MVC_TasteFormer_d256",
    ):
        sub_r1 = df_all_bio[
            (df_all_bio["model_variant"] == m_var)
            & (df_all_bio["rank_in_view"] == 1)
            & (df_all_bio["taste_view"].isin(["bitter", "sweet", "umami"]))
        ]
        n_total = len(sub_r1)
        sub_ne = sub_r1[~sub_r1["view_empty"].astype(bool)]
        n_ne = len(sub_ne)
        n_empty = n_total - n_ne
        pt = sub_ne["p_target_view"].to_numpy(dtype=np.float64)
        n_lt35 = int((pt < 0.35).sum())
        n_lt50 = int((pt < 0.50).sum())

        row = {
            "model_variant": m_var,
            "n_tastant_pairs_total": int(n_total),
            "n_tastant_pairs_nonempty": int(n_ne),
            "n_tastant_pairs_empty": int(n_empty),
            "rank1_p_target_mean": float(pt.mean()) if n_ne else float("nan"),
            "rank1_p_target_median": float(np.median(pt)) if n_ne else float("nan"),
            "rank1_p_target_min": float(pt.min()) if n_ne else float("nan"),
            "n_artifact_p_lt_035": n_lt35,
            "frac_artifact_p_lt_035": float(n_lt35 / n_ne) if n_ne else 0.0,
            "n_artifact_p_lt_050": n_lt50,
            "frac_artifact_p_lt_050": float(n_lt50 / n_ne) if n_ne else 0.0,
        }
        for f_name, v_name in flagged_pairs:
            hit = sub_r1[(sub_r1["food_id"] == f_name) & (sub_r1["taste_view"] == v_name)]
            col_k = f"{f_name}_{v_name}_top1"
            if len(hit) == 0:
                row[col_k] = "<NOT_IN_SET>"
            else:
                r0 = hit.iloc[0]
                if bool(r0["view_empty"]):
                    row[col_k] = "<EMPTY_VIEW>"
                else:
                    row[col_k] = f"{r0['compound_name']} (p={r0['p_target_view']:.3f}, idf={r0['idf']:.2f}, attn={r0['attention_weight']:.3f})"
        art_rows.append(row)

    df_art = pd.DataFrame(art_rows)
    df_art.to_csv(out_artifact_csv, index=False)
    logger.info(
        "Saved Block 1 conf-gate deliverables: summary=%d, stats=%d, artifact=%d",
        len(df_s), len(df_stats), len(df_art),
    )
    return {
        "summary": df_s,
        "stats": df_stats,
        "probes": df_p,
        "artifact": df_art,
        "attended": df_att_cg,
    }
