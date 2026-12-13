"""Phase 2.5 representations: IDF-Guided Molecular Pooling, MVC-TasteFormer-v2, and Fusion.

All Phase 2.5 artifacts and caches are strictly separated under `results/phase2_5/`
so existing Phase 2 files under `results/` and `results/cache/` are never modified.
All representations are strictly unsupervised (zero FlavorDB2 category label access).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import normalize

from food_embeddings.data import FoodDataset
from food_embeddings.utils import (
    DEFAULT_SEEDS,
    RESULTS_DIR,
    TASTE_NAMES,
    get_device,
    l2_normalize,
    set_global_seed,
)

logger = logging.getLogger(__name__)

# Strictly separated Phase 2.5 output & cache directories (never overwrites Phase 2)
PHASE2_5_DIR = RESULTS_DIR / "phase2_5"
PHASE2_5_EMBEDDINGS_DIR = PHASE2_5_DIR / "cache" / "food_embeddings"
PHASE2_5_EVAL_PARTS_DIR = PHASE2_5_DIR / "cache" / "eval_parts"
PHASE2_5_INTERP_DIR = PHASE2_5_DIR / "interpretability"

# Exact 16 representative foods exported in Phase 2 interpretability audit
PHASE2_REPRESENTATIVE_FOODS = [
    "Apple", "Banana", "Strawberry", "Lemon",
    "Coffee", "Green tea", "Red wine", "Beer", "Black tea",
    "Cinnamon", "Garlic", "Ginger",
    "Chicken", "Broccoli", "Almond", "Peanut",
]


def ensure_phase2_5_dirs(base_dir: Path = PHASE2_5_DIR) -> None:
    """Create separated Phase 2.5 output and cache directories."""
    for d in (
        base_dir,
        base_dir / "cache" / "food_embeddings",
        base_dir / "cache" / "eval_parts",
        base_dir / "interpretability",
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_phase2_5_embedding(
    name: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    meta: Optional[dict] = None,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> Path:
    """Save aligned food embedding matrix into Phase 2.5 isolated cache directory."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = cache_dir / f"{name}.npz"
    payload: dict = {
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "food_ids": np.asarray(food_ids, dtype=object),
    }
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_phase2_5_embedding(
    name: str,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> tuple[np.ndarray, list[str]]:
    """Load cached Phase 2.5 food embedding matrix and food_ids."""
    path = cache_dir / f"{name}.npz"
    data = np.load(path, allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]


# ---------------------------------------------------------------------------
# Section 3: Shared Smooth IDF Definition (strictly unsupervised)
# ---------------------------------------------------------------------------

def compute_smooth_idf(presence_csr: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth IDF and z-scored IDF strictly from binary food-compound presence X.

    df(c) = sum_f X_{f,c}
    idf(c) = log((N + 1) / (df(c) + 1)) + 1
    idf_z(c) = (idf(c) - mean(idf)) / (std(idf) + 1e-8)

    Returns:
        (idf [V, float32], idf_z [V, float32], df [V, float64])
    """
    X = presence_csr.tocsr()
    N = X.shape[0]
    df = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
    idf = np.log((float(N) + 1.0) / (df + 1.0)) + 1.0
    idf_z = (idf - float(idf.mean())) / (float(idf.std()) + 1e-8)

    assert np.isfinite(idf).all() and (idf > 0.0).all(), "Smooth IDF must be strictly finite and positive!"
    assert np.isfinite(idf_z).all(), "Z-scored IDF contains non-finite values!"
    return idf.astype(np.float32), idf_z.astype(np.float32), df


# ---------------------------------------------------------------------------
# Block 1: IDF-Guided Sparse & Non-Parametric Molecular Models (11 models)
# ---------------------------------------------------------------------------

def build_taste_weighted_tfidf_baselines(
    dataset: FoodDataset,
    idf: np.ndarray,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build 3 Taste-Weighted TF-IDF + SVD baselines (strictly unsupervised)."""
    X_bin = dataset.presence_csr.astype(np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    taste_probs = dataset.taste_probs.astype(np.float64)  # (V, 4)

    view_mats: list[sparse.csr_matrix] = []
    for t in range(4):
        col_weights = idf_64 * taste_probs[:, t]
        M_t = X_bin.multiply(col_weights).tocsr()
        M_t = normalize(M_t, norm="l2", axis=1)
        view_mats.append(M_t)

    M_stacked = sparse.hstack(view_mats, format="csr")
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1 & 2. Stacked 4-view Taste-Weighted TF-IDF + TruncatedSVD (d=100, d=200)
    for d in (100, 200):
        var = f"TasteWeighted_TFIDF_SVD_d{d}"
        stem = f"Baseline__{var}__seed{seed}"
        if save_cache and (cache_dir / f"{stem}.npz").exists():
            Z, fids = load_phase2_5_embedding(stem, cache_dir=cache_dir)
            assert fids == dataset.food_ids
            outputs[("Baseline", var, seed)] = Z
            continue
        eff_d = min(d, M_stacked.shape[0] - 1, M_stacked.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_d, random_state=seed)
        Z = svd.fit_transform(M_stacked).astype(np.float32)
        outputs[("Baseline", var, seed)] = Z
        if save_cache:
            save_phase2_5_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
        logger.info("Built Baseline::%s shape=%s (explained_var=%.4f)", var, Z.shape, float(svd.explained_variance_ratio_.sum()))

    # 3. Per-view Independent SVD (25D per taste view -> L2-normalize each -> concat 100D)
    per_view_blocks = []
    for t, t_name in enumerate(TASTE_NAMES):
        eff_d = min(25, view_mats[t].shape[0] - 1, view_mats[t].shape[1] - 1)
        svd_t = TruncatedSVD(n_components=eff_d, random_state=seed)
        Z_t = svd_t.fit_transform(view_mats[t]).astype(np.float32)
        per_view_blocks.append(l2_normalize(Z_t))
    Z_perview = np.concatenate(per_view_blocks, axis=1).astype(np.float32)
    var_pv = "TasteWeighted_TFIDF_PerViewSVD_d100"
    outputs[("Baseline", var_pv, seed)] = Z_perview
    if save_cache:
        save_phase2_5_embedding(f"Baseline__{var_pv}__seed{seed}", Z_perview, dataset.food_ids, cache_dir=cache_dir)
    logger.info("Built Baseline::%s shape=%s", var_pv, Z_perview.shape)

    return outputs


def build_idf_mol_baselines(
    dataset: FoodDataset,
    mol_embeddings: np.ndarray,
    idf: np.ndarray,
    backbone_name: str,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build 4 IDF-weighted non-parametric molecular food embeddings for a frozen backbone.

    Variants:
      - {backbone_name}_IDFPool (d_mol)
      - {backbone_name}_IDFTastePool (4 * d_mol, per-view L2-normalized)
      - {backbone_name}_IDFTastePool_PCA100 (100D)
      - {backbone_name}_IDFTastePool_PCA200 (200D)
    """
    X_bin = dataset.presence_csr.astype(np.float64)
    E = np.asarray(mol_embeddings, dtype=np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    taste_probs = dataset.taste_probs.astype(np.float64)  # (V, 4)

    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Single-view IDF-weighted mean
    W_idf = X_bin.multiply(idf_64).tocsr()
    denom_idf = np.asarray(W_idf.sum(axis=1)).ravel() + 1e-8
    U_idf = ((W_idf @ E) / denom_idf[:, None]).astype(np.float32)
    var_idf = f"{backbone_name}_IDFPool"
    outputs[("MolEncoder", var_idf, seed)] = U_idf
    if save_cache:
        save_phase2_5_embedding(f"MolEncoder__{var_idf}__seed{seed}", U_idf, dataset.food_ids, cache_dir=cache_dir)
    logger.info("Built MolEncoder::%s shape=%s", var_idf, U_idf.shape)

    # 2. 4-view IDF x taste-weighted mean, L2-normalized per view, concatenated
    view_blocks = []
    for t in range(4):
        w_t = idf_64 * taste_probs[:, t]
        W_t = X_bin.multiply(w_t).tocsr()
        denom_t = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U_t = ((W_t @ E) / denom_t[:, None]).astype(np.float32)
        view_blocks.append(l2_normalize(U_t))
    U_idftaste = np.concatenate(view_blocks, axis=1).astype(np.float32)
    var_tp = f"{backbone_name}_IDFTastePool"
    outputs[("MolEncoder", var_tp, seed)] = U_idftaste
    if save_cache:
        save_phase2_5_embedding(f"MolEncoder__{var_tp}__seed{seed}", U_idftaste, dataset.food_ids, cache_dir=cache_dir)
    logger.info("Built MolEncoder::%s shape=%s", var_tp, U_idftaste.shape)

    # 3 & 4. PCA(100) and PCA(200) on L2-normalized concatenated *_IDFTastePool (centered, whiten=False)
    U_idftaste_l2 = l2_normalize(U_idftaste).astype(np.float64)
    for d in (100, 200):
        var_pca = f"{backbone_name}_IDFTastePool_PCA{d}"
        eff_d = min(d, U_idftaste_l2.shape[0] - 1, U_idftaste_l2.shape[1])
        pca = PCA(n_components=eff_d, whiten=False, random_state=seed)
        Z_pca = pca.fit_transform(U_idftaste_l2).astype(np.float32)
        outputs[("MolEncoder", var_pca, seed)] = Z_pca
        if save_cache:
            save_phase2_5_embedding(f"MolEncoder__{var_pca}__seed{seed}", Z_pca, dataset.food_ids, cache_dir=cache_dir)
        logger.info(
            "Built MolEncoder::%s shape=%s (explained_var=%.4f)",
            var_pca,
            Z_pca.shape,
            float(pca.explained_variance_ratio_.sum()),
        )

    return outputs


# ---------------------------------------------------------------------------
# Block 2: MVC-TasteFormer-v2 (4 variants x 5 seeds = 20 models)
# ---------------------------------------------------------------------------

def build_idf_taste_topk_view_tensors(
    dataset: FoodDataset,
    idf: np.ndarray,
    K: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Select top-K compounds per (food, taste view) ranked descending by s_t(c) = idf(c) * p_t(c).

    Ties are broken deterministically by ascending compound_id.
    Returns:
        indices: (N, 4, K) int64
        pad_mask: (N, 4, K) bool (True = padded)
    """
    N = dataset.n_foods
    V = dataset.n_compounds
    idf_64 = np.asarray(idf, dtype=np.float64)
    taste_probs = dataset.taste_probs.astype(np.float64)  # (V, 4)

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
        m = min(len(fc), K)
        for t in range(4):
            ranks = global_ranks[t][fc]
            if len(fc) <= K:
                top_c = fc[np.argsort(ranks)]
            else:
                part = np.argpartition(ranks, K)[:K]
                top_c = fc[part[np.argsort(ranks[part])]]
            indices[i, t, :m] = top_c
            pad_mask[i, t, :m] = False

    return indices, pad_mask


def compute_full_idf_taste_summaries(
    presence_csr: sparse.csr_matrix,
    mol_embeddings: np.ndarray,
    idf: np.ndarray,
    taste_probs: np.ndarray,
) -> np.ndarray:
    """Compute exact full-compound IDF*taste view summaries u_t^idf(f) of shape (N, 4, d_mol)."""
    X_bin = presence_csr.astype(np.float64)
    E = np.asarray(mol_embeddings, dtype=np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    tp_64 = np.asarray(taste_probs, dtype=np.float64)

    N = X_bin.shape[0]
    d_mol = E.shape[1]
    U = np.zeros((N, 4, d_mol), dtype=np.float32)
    for t in range(4):
        w_t = idf_64 * tp_64[:, t]
        W_t = X_bin.multiply(w_t).tocsr()
        denom_t = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U[:, t, :] = ((W_t @ E) / denom_t[:, None]).astype(np.float32)
    return U


class MVCTasteFormerV2(nn.Module):
    """Permutation-invariant Multi-View Contrastive Taste Transformer v2.

    Upgrades over Phase 2 MVC_TasteFormer:
    1. Input features include standardized smooth IDF: [e_mol(c) || p(c) || idf_z(c)].
    2. Top-K views ranked by IDF * p_t(c) with NO rank positional embeddings.
    3. Scaled-cosine attention pooling (sharp PMA) with learnable temperature s_t in [1, 15].
    4. Residual sigmoid-gated fusion with full-compound IDF-taste summary u_t^idf(f),
       regularized with independent per-view training-time compound dropout (p=0.20).
    """

    def __init__(
        self,
        d_mol: int,
        d_h: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        proj_dim: int = 64,
        use_gate: bool = True,
        init_scale: float = 5.0,
        min_scale: float = 1.0,
        max_scale: float = 15.0,
    ) -> None:
        super().__init__()
        self.d_mol = d_mol
        self.d_h = d_h
        self.use_gate = use_gate
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

        # Compound projection: [e_mol || p(c) (4) || idf_z(c) (1)] -> d_h
        self.input_proj = nn.Sequential(
            nn.Linear(d_mol + 5, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
        )
        # Permutation-invariant: ONLY learnable view embedding (no rank PE)
        self.view_embed = nn.Embedding(4, d_h)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_h,
            nhead=n_heads,
            dim_feedforward=2 * d_h,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )

        # Scaled-cosine PMA pooling parameters
        self.view_queries = nn.Parameter(torch.randn(4, d_h) * 0.02)
        self.view_log_scales = nn.Parameter(torch.full((4,), math.log(float(init_scale))))

        # Residual gated fusion with full-compound IDF-taste summary u_t^idf(f)
        if use_gate:
            self.ctx_proj = nn.Sequential(
                nn.Linear(d_mol, d_h),
                nn.LayerNorm(d_h),
                nn.GELU(),
            )
            self.gate_linear = nn.Linear(2 * d_h, d_h)

        # Shared contrastive projection head
        self.proj_head = nn.Sequential(
            nn.Linear(d_h, d_h),
            nn.ReLU(),
            nn.Linear(d_h, proj_dim),
        )

    def get_scales(self) -> torch.Tensor:
        """Return clamped positive logit scales s_t in [min_scale, max_scale], shape (4,)."""
        return torch.clamp(torch.exp(self.view_log_scales), min=self.min_scale, max=self.max_scale)

    def forward_view(
        self,
        view_x: torch.Tensor,
        pad_mask: torch.Tensor,
        view_id: int,
        ctx_u: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode a single taste view for a batch of foods.

        Args:
            view_x: (B, K, d_mol + 5)
            pad_mask: (B, K) bool, True = padded / dropped
            view_id: int in {0, 1, 2, 3}
            ctx_u: optional (B, d_mol) full-compound IDF-taste summary u_t^idf(f)

        Returns:
            h_t: (B, d_h) fused view representation (pre-L2-norm)
            z_t: (B, proj_dim) L2-normalized contrastive projection
            attn_weights: (B, K) scaled-cosine attention weights (strictly 0.0 where pad_mask is True)
            gate_mean: (B,) mean sigmoid gate value per food (zeros if use_gate=False)
        """
        B, K, _ = view_x.shape
        device = view_x.device

        x_proj = self.input_proj(view_x)  # (B, K, d_h)
        v_emb = self.view_embed(torch.tensor(view_id, device=device, dtype=torch.long))
        tokens = x_proj + v_emb.view(1, 1, self.d_h)

        # Zero out padded token inputs before encoder for cleanliness
        tokens = tokens.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        H = self.encoder(tokens, src_key_padding_mask=pad_mask)  # (B, K, d_h)

        # Scaled-cosine attention pooling (Sharp PMA)
        q_t = self.view_queries[view_id]  # (d_h,)
        s_t = self.get_scales()[view_id]  # scalar tensor in [1.0, 15.0]
        q_norm = torch.linalg.vector_norm(q_t)  # scalar
        H_norm = torch.linalg.vector_norm(H, dim=-1)  # (B, K)
        cos_sim = torch.einsum("bkd,d->bk", H, q_t) / (q_norm * H_norm + 1e-8)
        logits = s_t * cos_sim

        # Strictly mask padded tokens before and after softmax
        logits = logits.masked_fill(pad_mask, -1e9)
        attn_weights = torch.softmax(logits, dim=-1)
        attn_weights = attn_weights.masked_fill(pad_mask, 0.0)
        # Re-normalize over valid tokens so sum(valid) == 1.0 exactly
        attn_sum = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn_weights = attn_weights / attn_sum

        h_attn = torch.einsum("bk,bkd->bd", attn_weights, H)  # (B, d_h)

        if self.use_gate:
            if ctx_u is None:
                raise ValueError("ctx_u must be provided when use_gate=True.")
            c_t = self.ctx_proj(ctx_u)  # (B, d_h)
            g_t = torch.sigmoid(self.gate_linear(torch.cat([h_attn, c_t], dim=-1)))  # (B, d_h)
            h_t = g_t * h_attn + (1.0 - g_t) * c_t
            gate_mean = g_t.mean(dim=-1)  # (B,)
        else:
            h_t = h_attn
            gate_mean = torch.zeros(B, device=device, dtype=h_t.dtype)

        z_t = F.normalize(self.proj_head(h_t), p=2, dim=-1, eps=1e-8)
        return h_t, z_t, attn_weights, gate_mean


def _symmetric_infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Symmetric NT-Xent / InfoNCE loss between two views of the same batch."""
    B = z_a.shape[0]
    logits = (z_a @ z_b.T) / tau
    targets = torch.arange(B, device=z_a.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def sample_dropped_view_inputs(
    batch_indices: np.ndarray,
    view_indices_batch: torch.Tensor,
    view_pad_batch: torch.Tensor,
    view_id: int,
    food_compounds_list: list[np.ndarray],
    mol_emb_gpu: torch.Tensor,
    idf_taste_w_gpu: torch.Tensor,
    p_drop: float,
    compute_ctx: bool,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply independent training-time compound dropout (p_drop) consistently to BOTH
    the top-K sequence and the full-compound set computing u_t^idf(f), always retaining >= 1 compound.

    Args:
        batch_indices: numpy array of food indices in current batch (length B)
        view_indices_batch: (B, K) int64 compound indices on device
        view_pad_batch: (B, K) bool padding mask on device (True = padded)
        view_id: int in {0, 1, 2, 3}
        food_compounds_list: list of int32 arrays of compound indices C(f)
        mol_emb_gpu: (V, d_mol) float32 on device
        idf_taste_w_gpu: (4, V) float32 precomputed idf(c) * p_t(c) on device
        p_drop: dropout probability in [0, 1)
        compute_ctx: whether to compute dropout-masked full-compound u_t^idf(f)

    Returns:
        dropped_pad_mask: (B, K) bool
        ctx_u: (B, d_mol) float32 or None
    """
    B, K = view_indices_batch.shape
    V = mol_emb_gpu.shape[0]
    device = view_indices_batch.device

    # Per-(food, compound) Bernoulli keep mask for this view (B x V bool ~ 3.5 MB for B=64)
    keep_bv = torch.rand((B, V), device=device) >= p_drop

    # 1. Apply to top-K sequence while guaranteeing >= 1 valid token per food
    seq_keep = keep_bv.gather(1, view_indices_batch)  # (B, K)
    valid_orig = ~view_pad_batch
    valid_after = valid_orig & seq_keep

    # Safeguard: if any row dropped all valid tokens, keep its first valid token (highest IDF*taste)
    empty_rows = ~valid_after.any(dim=1)
    if empty_rows.any():
        first_valid = valid_orig.float().argmax(dim=1)
        row_ids = torch.nonzero(empty_rows, as_tuple=False).squeeze(-1)
        valid_after[row_ids, first_valid[row_ids]] = True
        # Mirror retention in keep_bv for consistency with full-compound summary
        kept_cids = view_indices_batch[row_ids, first_valid[row_ids]]
        keep_bv[row_ids, kept_cids] = True

    dropped_pad_mask = ~valid_after

    if not compute_ctx:
        return dropped_pad_mask, None

    # 2. Compute dropout-masked full-compound summary u_t^idf(f) via exact sparse matmul on GPU
    row_chunks = []
    col_chunks = []
    for b_pos, f_idx in enumerate(batch_indices):
        fc = food_compounds_list[int(f_idx)]
        row_chunks.append(np.full(len(fc), b_pos, dtype=np.int64))
        col_chunks.append(fc.astype(np.int64, copy=False))

    rows_t = torch.from_numpy(np.concatenate(row_chunks)).to(device=device, non_blocking=True)
    cols_t = torch.from_numpy(np.concatenate(col_chunks)).to(device=device, non_blocking=True)

    edge_keep = keep_bv[rows_t, cols_t]
    edge_w = idf_taste_w_gpu[view_id, cols_t] * edge_keep.to(dtype=idf_taste_w_gpu.dtype)

    # Accumulate per-food weight denominators
    denom = torch.zeros(B, device=device, dtype=edge_w.dtype)
    denom.index_add_(0, rows_t, edge_w)

    # Safeguard: if any food had 0 total weight after dropout, fall back to its first valid top-K compound
    zero_denom = denom <= 1e-12
    if zero_denom.any():
        z_rows = torch.nonzero(zero_denom, as_tuple=False).squeeze(-1)
        fb_cols = view_indices_batch[z_rows, 0]
        fb_w = torch.ones_like(z_rows, dtype=edge_w.dtype)
        rows_t = torch.cat([rows_t, z_rows], dim=0)
        cols_t = torch.cat([cols_t, fb_cols], dim=0)
        edge_w = torch.cat([edge_w, fb_w], dim=0)
        denom = torch.zeros(B, device=device, dtype=edge_w.dtype)
        denom.index_add_(0, rows_t, edge_w)

    norm_w = edge_w / (denom[rows_t] + 1e-8)
    sp_w = torch.sparse_coo_tensor(
        torch.stack([rows_t, cols_t], dim=0),
        norm_w,
        size=(B, V),
        device=device,
        check_invariants=False,
    ).coalesce()
    ctx_u = torch.sparse.mm(sp_w, mol_emb_gpu)  # (B, d_mol)
    return dropped_pad_mask, ctx_u


@dataclass
class MVCTasteFormerV2Result:
    embeddings: np.ndarray  # (N, 4 * d_h), float32, per-view L2-normalized
    attention_weights: np.ndarray  # (N, 4, K), float32
    gate_means: np.ndarray  # (N, 4), float32
    view_indices: np.ndarray  # (N, 4, K), int64
    view_pad_masks: np.ndarray  # (N, 4, K), bool
    learned_scales: np.ndarray  # (4,), float32
    final_loss: float


def train_mvc_tasteformer_v2(
    dataset: FoodDataset,
    mol_embeddings: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    K: int = 64,
    d_h: int = 64,
    use_gate: bool = True,
    p_drop: float = 0.20,
    tau: float = 0.1,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: Optional[str] = None,
) -> MVCTasteFormerV2Result:
    """Train MVC-TasteFormer-v2 strictly unsupervised on all foods in `dataset`."""
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    N = dataset.n_foods
    V, d_mol = mol_embeddings.shape

    view_indices, view_pad_masks = build_idf_taste_topk_view_tensors(dataset, idf, K=K)
    full_ctx_np = compute_full_idf_taste_summaries(
        dataset.presence_csr, mol_embeddings, idf, dataset.taste_probs
    )  # (N, 4, d_mol)

    # Compound feature lookup table on device: [e_mol || p(c) || idf_z(c)] -> (V, d_mol + 5)
    comp_feats_np = np.concatenate(
        [
            mol_embeddings.astype(np.float32),
            dataset.taste_probs.astype(np.float32),
            idf_z.astype(np.float32)[:, None],
        ],
        axis=1,
    )
    comp_feats_gpu = torch.from_numpy(comp_feats_np).to(dev)
    mol_emb_gpu = torch.from_numpy(mol_embeddings.astype(np.float32)).to(dev)
    idf_taste_w_np = (idf.astype(np.float32)[None, :] * dataset.taste_probs.astype(np.float32).T)  # (4, V)
    idf_taste_w_gpu = torch.from_numpy(idf_taste_w_np).to(dev)

    view_idx_gpu = torch.from_numpy(view_indices).to(dev)
    view_pad_gpu = torch.from_numpy(view_pad_masks).to(dev)
    full_ctx_gpu = torch.from_numpy(full_ctx_np).to(dev)

    model = MVCTasteFormerV2(
        d_mol=d_mol,
        d_h=d_h,
        n_layers=2,
        n_heads=4,
        dropout=0.2,
        proj_dim=64,
        use_gate=use_gate,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = np.random.default_rng(seed)

    view_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    final_loss = 0.0

    model.train()
    for epoch in range(epochs):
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
            for t in range(4):
                c_idx = view_idx_gpu[b_t, t]  # (B, K)
                pad_orig = view_pad_gpu[b_t, t]  # (B, K)
                pad_drop, ctx_u = sample_dropped_view_inputs(
                    batch_indices=batch_np,
                    view_indices_batch=c_idx,
                    view_pad_batch=pad_orig,
                    view_id=t,
                    food_compounds_list=dataset.food_compounds,
                    mol_emb_gpu=mol_emb_gpu,
                    idf_taste_w_gpu=idf_taste_w_gpu,
                    p_drop=p_drop,
                    compute_ctx=use_gate,
                )
                vx = comp_feats_gpu[c_idx]  # (B, K, d_mol + 5)
                _, z_t, _, _ = model.forward_view(vx, pad_drop, view_id=t, ctx_u=ctx_u)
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

    # Deterministic inference (zero dropout, exact full-compound summaries)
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
                ctx_u = full_ctx_gpu[b_t, t] if use_gate else None
                h_t, _, attn_t, g_mean = model.forward_view(vx, pad_m, view_id=t, ctx_u=ctx_u)
                h_t_l2 = F.normalize(h_t, p=2, dim=-1, eps=1e-12)
                h_blocks.append(h_t_l2.cpu().numpy())
                all_attn[start:end, t, :] = attn_t.cpu().numpy()
                all_gates[start:end, t] = g_mean.cpu().numpy()
            all_h[start:end, :] = np.concatenate(h_blocks, axis=1)

        scales_np = model.get_scales().cpu().numpy().astype(np.float32)

    return MVCTasteFormerV2Result(
        embeddings=all_h,
        attention_weights=all_attn,
        gate_means=all_gates,
        view_indices=view_indices,
        view_pad_masks=view_pad_masks,
        learned_scales=scales_np,
        final_loss=final_loss,
    )


def run_all_mvc_v2_experiments(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    chemberta_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = 100,
    batch_size: int = 64,
    variants_filter: Optional[set[str]] = None,
    save_cache: bool = True,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
    interp_out_path: Optional[Path] = PHASE2_5_INTERP_DIR / "top_attended_compounds_v2.csv",
) -> tuple[dict[tuple[str, str, int], np.ndarray], Optional[MVCTasteFormerV2Result]]:
    """Train/load all 4 MVC-TasteFormer-v2 variants x 5 seeds = 20 models."""
    variant_specs = [
        ("MVC_TasteFormer_v2_d256", molformer_emb, 64, True),
        ("MVC_TasteFormer_v2_d128", molformer_emb, 32, True),
        ("MVC_TasteFormer_v2_ChemBERTa_d256", chemberta_emb, 64, True),
        ("MVC_TasteFormer_v2_NoGate_d256", molformer_emb, 64, False),
    ]

    results: dict[tuple[str, str, int], np.ndarray] = {}
    interp_res: Optional[MVCTasteFormerV2Result] = None

    for var_name, mol_e, d_h, use_gate in variant_specs:
        if variants_filter is not None and var_name not in variants_filter:
            continue
        for seed in seeds:
            stem = f"Transformer__{var_name}__seed{seed}"
            cache_file = cache_dir / f"{stem}.npz"
            need_interp = (
                var_name == "MVC_TasteFormer_v2_d256"
                and seed == seeds[0]
                and interp_out_path is not None
                and not interp_out_path.exists()
            )
            if save_cache and cache_file.exists() and not need_interp:
                emb, fids = load_phase2_5_embedding(stem, cache_dir=cache_dir)
                assert fids == dataset.food_ids, f"food_id mismatch in cached {stem}"
                results[("Transformer", var_name, seed)] = emb
                logger.info("Loaded cached %s (shape=%s)", stem, emb.shape)
                continue

            logger.info(
                "Training %s (d_h=%d -> %dD, use_gate=%s, epochs=%d, seed=%d)...",
                var_name,
                d_h,
                4 * d_h,
                use_gate,
                epochs,
                seed,
            )
            res = train_mvc_tasteformer_v2(
                dataset=dataset,
                mol_embeddings=mol_e,
                idf=idf,
                idf_z=idf_z,
                K=64,
                d_h=d_h,
                use_gate=use_gate,
                p_drop=0.20,
                tau=0.1,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
            )
            logger.info(
                "Finished %s seed=%d | final_loss=%.4f | scales=%s | mean_gate=%.3f",
                var_name,
                seed,
                res.final_loss,
                np.round(res.learned_scales, 2).tolist(),
                float(res.gate_means.mean()),
            )
            results[("Transformer", var_name, seed)] = res.embeddings
            if save_cache:
                save_phase2_5_embedding(
                    stem,
                    res.embeddings,
                    dataset.food_ids,
                    meta={
                        "final_loss": res.final_loss,
                        "learned_scales": res.learned_scales,
                        "gate_mean": float(res.gate_means.mean()),
                    },
                    cache_dir=cache_dir,
                )
            if var_name == "MVC_TasteFormer_v2_d256" and seed == seeds[0]:
                interp_res = res
                if interp_out_path is not None:
                    export_top_attended_compounds_v2(
                        dataset=dataset,
                        idf=idf,
                        result=res,
                        top_n=5,
                        out_path=interp_out_path,
                    )

    return results, interp_res


# ---------------------------------------------------------------------------
# Block 3: Strictly Unsupervised Compositional + Molecular-Taste Fusion (14 models)
# ---------------------------------------------------------------------------

def fuse_l2_concat(X_a: np.ndarray, X_b: np.ndarray) -> np.ndarray:
    """Row-wise L2-normalize each embedding block and concatenate with equal weight (zero labels)."""
    assert X_a.shape[0] == X_b.shape[0], f"Row mismatch: {X_a.shape[0]} vs {X_b.shape[0]}"
    return np.concatenate([l2_normalize(X_a), l2_normalize(X_b)], axis=1).astype(np.float32)


def fuse_joint_pca(
    X_a: np.ndarray,
    X_b: np.ndarray,
    n_components: int = 100,
    random_state: int = 42,
) -> np.ndarray:
    """Concatenate unit-norm blocks and apply unsupervised centered PCA (whiten=False, zero labels)."""
    X_cat = fuse_l2_concat(X_a, X_b).astype(np.float64)
    eff_d = min(n_components, X_cat.shape[0] - 1, X_cat.shape[1])
    pca = PCA(n_components=eff_d, whiten=False, random_state=random_state)
    return pca.fit_transform(X_cat).astype(np.float32)


def build_all_fusion_representations(
    food_ids: list[str],
    tfidf_svd_d100: np.ndarray,
    taste_tfidf_svd_d100: np.ndarray,
    molformer_idftaste_pca100: np.ndarray,
    mvc_v2_d128_by_seed: dict[int, np.ndarray],
    seed_det: int = 42,
    save_cache: bool = True,
    cache_dir: Path = PHASE2_5_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build all 14 unsupervised Fusion representations (strictly zero label inputs)."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    det_pairs = [
        (
            "TFIDF100_MoLFormerIDFTastePCA100_Concat200",
            "TFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
            tfidf_svd_d100,
            molformer_idftaste_pca100,
        ),
        (
            "TasteTFIDF100_MoLFormerIDFTastePCA100_Concat200",
            "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100",
            taste_tfidf_svd_d100,
            molformer_idftaste_pca100,
        ),
    ]
    for var_cat, var_pca, Xa, Xb in det_pairs:
        Z_cat = fuse_l2_concat(Xa, Xb)
        Z_pca = fuse_joint_pca(Xa, Xb, n_components=100, random_state=seed_det)
        outputs[("Fusion", var_cat, seed_det)] = Z_cat
        outputs[("Fusion", var_pca, seed_det)] = Z_pca
        if save_cache:
            save_phase2_5_embedding(f"Fusion__{var_cat}__seed{seed_det}", Z_cat, food_ids, cache_dir=cache_dir)
            save_phase2_5_embedding(f"Fusion__{var_pca}__seed{seed_det}", Z_pca, food_ids, cache_dir=cache_dir)
        logger.info("Built Fusion::%s (%s) & %s (%s)", var_cat, Z_cat.shape, var_pca, Z_pca.shape)

    # Multi-seed Fusion with MVC_TasteFormer_v2_d128 (seeds 42..46 -> 5 Concat + 5 JointPCA = 10)
    for seed, X_mvc in sorted(mvc_v2_d128_by_seed.items()):
        var_cat = "TFIDF100_MVCv2_d128_Concat228"
        var_pca = "TFIDF100_MVCv2_d128_JointPCA100"
        Z_cat = fuse_l2_concat(tfidf_svd_d100, X_mvc)
        Z_pca = fuse_joint_pca(tfidf_svd_d100, X_mvc, n_components=100, random_state=42)
        outputs[("Fusion", var_cat, seed)] = Z_cat
        outputs[("Fusion", var_pca, seed)] = Z_pca
        if save_cache:
            save_phase2_5_embedding(f"Fusion__{var_cat}__seed{seed}", Z_cat, food_ids, cache_dir=cache_dir)
            save_phase2_5_embedding(f"Fusion__{var_pca}__seed{seed}", Z_pca, food_ids, cache_dir=cache_dir)
        logger.info("Built Fusion::%s & %s (seed=%d)", var_cat, var_pca, seed)

    return outputs


# ---------------------------------------------------------------------------
# Section 5.2: Interpretability & Attention Sharpness Audit
# ---------------------------------------------------------------------------

def export_top_attended_compounds_v2(
    dataset: FoodDataset,
    idf: np.ndarray,
    result: MVCTasteFormerV2Result,
    top_n: int = 5,
    out_path: Path = PHASE2_5_INTERP_DIR / "top_attended_compounds_v2.csv",
) -> pd.DataFrame:
    """Export top-5 attended compounds per view for the exact 16 Phase 2 representative foods.

    Includes `idf`, `idf_x_taste_score`, `attention_weight`, `gate_mean`, and
    `normalized_entropy` = H(alpha_t) / log(|C_K(f)|) in [0, 1].
    """
    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    selected_indices = [fid_to_idx[f] for f in PHASE2_REPRESENTATIVE_FOODS if f in fid_to_idx]

    if len(selected_indices) < 8:
        seen_cats: dict[str, int] = {}
        for i, cat in enumerate(dataset.categories):
            if i in selected_indices:
                continue
            if seen_cats.get(cat, 0) < 2:
                selected_indices.append(i)
                seen_cats[cat] = seen_cats.get(cat, 0) + 1
            if len(selected_indices) >= min(16, dataset.n_foods):
                break

    rows = []
    for f_idx in selected_indices:
        fid = dataset.food_ids[f_idx]
        cat = dataset.categories[f_idx]
        for t, t_name in enumerate(TASTE_NAMES):
            attn = result.attention_weights[f_idx, t]  # (K,)
            pad = result.view_pad_masks[f_idx, t]  # (K,)
            c_idx = result.view_indices[f_idx, t]  # (K,)
            g_mean = float(result.gate_means[f_idx, t])

            valid_pos = np.flatnonzero(~pad)
            n_valid = len(valid_pos)
            if n_valid == 0:
                continue

            valid_attn = attn[valid_pos].astype(np.float64)
            if n_valid > 1:
                entropy = float(-np.sum(valid_attn * np.log(np.clip(valid_attn, 1e-12, 1.0))))
                norm_entropy = float(entropy / np.log(float(n_valid)))
            else:
                norm_entropy = 0.0

            top_pos = valid_pos[np.argsort(-attn[valid_pos])[:top_n]]
            for rank_i, pos in enumerate(top_pos, start=1):
                cid_i = int(c_idx[pos])
                p = dataset.taste_probs[cid_i]
                idf_val = float(idf[cid_i])
                score_val = float(idf_val * float(p[t]))
                rows.append(
                    {
                        "food_id": fid,
                        "category": cat,
                        "taste_view": t_name,
                        "rank_in_view": rank_i,
                        "compound_id": dataset.compound_ids[cid_i],
                        "compound_name": dataset.compound_names[cid_i],
                        "parent_smiles": dataset.parent_smiles[cid_i],
                        "p_bitter": float(p[0]),
                        "p_sweet": float(p[1]),
                        "p_umami": float(p[2]),
                        "p_other": float(p[3]),
                        "idf": idf_val,
                        "idf_x_taste_score": score_val,
                        "attention_weight": float(attn[pos]),
                        "gate_mean": g_mean,
                        "normalized_entropy": norm_entropy,
                    }
                )

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info(
        "Exported %d Phase 2.5 interpretability rows to %s (mean top-1 attn=%.4f, mean norm_entropy=%.4f)",
        len(df),
        out_path,
        float(df[df["rank_in_view"] == 1]["attention_weight"].mean()) if len(df) else 0.0,
        float(df["normalized_entropy"].mean()) if len(df) else 0.0,
    )
    return df
