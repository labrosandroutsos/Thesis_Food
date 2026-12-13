"""PyTorch Multi-View Contrastive Chemical Transformer (MVC-TasteFormer) and ablations.

Implements strictly unsupervised contrastive representation learning (zero FlavorDB2 labels):
1. MVC_TasteFormer (full proposed model):
   - Per-compound feature x(c) = [e_mol(c) || p(c)] projected via Linear -> LayerNorm -> GELU (128D).
   - 4 taste views (bitter, sweet, umami, other): top-K compounds ranked descending by p_t(c)
     (K=64 primary, K=128 sensitivity), padded with boolean src_key_padding_mask.
   - Global summary token prepended at position 0 of every view: exact mean of projected x(c)
     across ALL c in C(f), preserving full chemical context for dense foods (median |C(f)|=4,076).
   - Learnable rank positional embedding + learnable view embedding (4 x 128).
   - Training-time stochastic compound dropout (p=0.15 on valid non-padded compound tokens,
     always preserving at least 1 valid compound token + global summary token).
   - Shared Pre-LN TransformerEncoder (2 layers, 4 heads, FFN 256, dropout 0.2).
   - View-specific Attention Pooling (PMA) with masked softmax guaranteeing strictly 0.0 weight
     on padded tokens; returns attention weights for interpretability.
   - All-pairs (6 pairs) symmetric InfoNCE loss (tau=0.1) over projection head g (128->128->64).
   - Exported food embedding: L2-normalized per-view concatenation [h_bit, h_swt, h_uma, h_oth] (512D).
2. MVC_TasteFormer_NoGlobalTok: omits global summary token (pure top-K views).
3. MVC_TasteFormer_NoRankPE: omits rank positional embeddings.
4. SetTransformer_SingleView: permutation-invariant single-view PMA over top-K compounds by
   max taste probability (no rank PE), trained with SimCLR-style two-subsample compound-dropout
   contrastive loss (p_drop=0.2), exported as L2-normalized 128D vector.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.utils import (
    DEFAULT_SEEDS,
    EMBEDDINGS_CACHE_DIR,
    INTERPRETABILITY_DIR,
    get_device,
    load_food_embedding,
    save_food_embedding,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)


def build_topk_view_tensors(
    dataset: FoodDataset,
    K: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded top-K compound indices and boolean padding masks for all 4 taste views."""
    N = dataset.n_foods
    V = dataset.n_compounds
    taste_probs = dataset.taste_probs  # (V, 4)

    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r

    global_ranks = []
    for t in range(4):
        order = np.lexsort((id_rank, -taste_probs[:, t]))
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


def build_singleview_topk_tensors(
    dataset: FoodDataset,
    K: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Build padded top-K compound indices by max_t p_t(c) for SetTransformer_SingleView."""
    N = dataset.n_foods
    V = dataset.n_compounds
    max_p = dataset.taste_probs.max(axis=1)

    id_rank = np.empty(V, dtype=np.int32)
    for r, idx in enumerate(np.argsort(dataset.compound_ids)):
        id_rank[idx] = r
    order = np.lexsort((id_rank, -max_p))
    global_rank = np.empty(V, dtype=np.int32)
    global_rank[order] = np.arange(V, dtype=np.int32)

    indices = np.zeros((N, K), dtype=np.int64)
    pad_mask = np.ones((N, K), dtype=bool)
    for i, fc in enumerate(dataset.food_compounds):
        m = min(len(fc), K)
        ranks = global_rank[fc]
        if len(fc) <= K:
            top_c = fc[np.argsort(ranks)]
        else:
            part = np.argpartition(ranks, K)[:K]
            top_c = fc[part[np.argsort(ranks[part])]]
        indices[i, :m] = top_c
        pad_mask[i, :m] = False
    return indices, pad_mask


def build_row_normalized_sparse_tensor(
    presence_csr,
    device: torch.device,
) -> torch.Tensor:
    """Convert scipy CSR presence matrix into a row-normalized PyTorch sparse COO tensor."""
    coo = presence_csr.tocoo()
    counts = np.asarray(presence_csr.sum(axis=1)).ravel().astype(np.float32)
    vals = (1.0 / np.maximum(counts[coo.row], 1.0)).astype(np.float32)
    idx = np.vstack([coo.row, coo.col])
    sp = torch.sparse_coo_tensor(
        torch.from_numpy(idx).long(),
        torch.from_numpy(vals).float(),
        size=presence_csr.shape,
        device=device,
        check_invariants=False,
    ).coalesce()
    return sp


def apply_compound_dropout(
    pad_mask: torch.Tensor,
    p_drop: float,
    training: bool,
) -> torch.Tensor:
    """Stochastically mask valid compound tokens (pad_mask=False -> True) with probability p_drop.

    Always guarantees at least 1 valid (non-padded) compound token per sequence.
    """
    if (not training) or p_drop <= 0.0:
        return pad_mask

    valid = ~pad_mask  # (B, K)
    drop_draw = (torch.rand_like(pad_mask, dtype=torch.float32) < p_drop) & valid
    new_mask = pad_mask | drop_draw

    all_masked = new_mask.all(dim=1)
    if all_masked.any():
        first_valid_idx = valid.long().argmax(dim=1)
        rows = torch.nonzero(all_masked, as_tuple=False).squeeze(-1)
        new_mask = new_mask.clone()
        new_mask[rows, first_valid_idx[rows]] = False
    return new_mask


def symmetric_infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    """Symmetric InfoNCE loss between two L2-normalized view batches (B, D)."""
    B = z_a.size(0)
    logits = torch.matmul(z_a, z_b.T) / tau
    labels = torch.arange(B, device=z_a.device)
    loss_ab = F.cross_entropy(logits, labels)
    loss_ba = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_ab + loss_ba)


class MaskedAttentionPooling(nn.Module):
    """View-specific Pooling by Attention (PMA) with strict 0.0 padding weights."""

    def __init__(self, d_model: int, n_views: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.queries = nn.Parameter(torch.empty(n_views, d_model))
        nn.init.normal_(self.queries, mean=0.0, std=0.02)

    def forward(
        self,
        h: torch.Tensor,
        pad_mask: torch.Tensor,
        view_id: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.queries[view_id]  # (D,)
        scores = torch.matmul(h, q) / math.sqrt(self.d_model)  # (B, L)
        scores = scores.masked_fill(pad_mask, float("-inf"))
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = attn_weights.masked_fill(pad_mask, 0.0)
        pooled = torch.sum(h * attn_weights.unsqueeze(-1), dim=1)
        return pooled, attn_weights


class MVCTasteFormer(nn.Module):
    """Multi-View Contrastive Chemical Transformer with optional Global Summary Token & Rank PE."""

    def __init__(
        self,
        in_dim: int,
        K: int = 64,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        compound_dropout: float = 0.15,
        proj_dim: int = 64,
        use_global_token: bool = True,
        use_rank_pe: bool = True,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.K = K
        self.d_model = d_model
        self.compound_dropout = compound_dropout
        self.use_global_token = use_global_token
        self.use_rank_pe = use_rank_pe
        self.seq_len = K + 1 if use_global_token else K

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.rank_emb = nn.Embedding(self.seq_len, d_model) if use_rank_pe else None
        self.view_emb = nn.Embedding(4, d_model)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.pma = MaskedAttentionPooling(d_model=d_model, n_views=4)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, proj_dim),
        )

    def encode_view(
        self,
        view_x: torch.Tensor,
        comp_pad_mask: torch.Tensor,
        view_id: int,
        global_tok: Optional[torch.Tensor] = None,
        apply_dropout: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K, _ = view_x.shape
        device = view_x.device

        tokens = self.input_proj(view_x)  # (B, K, d_model)
        eff_comp_mask = apply_compound_dropout(
            comp_pad_mask, p_drop=self.compound_dropout, training=apply_dropout
        )

        if self.use_global_token:
            if global_tok is None:
                valid_f = (~eff_comp_mask).unsqueeze(-1).float()
                global_tok = (tokens * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp(min=1.0)
            tokens = torch.cat([global_tok.unsqueeze(1), tokens], dim=1)  # (B, K+1, d_model)
            global_mask = torch.zeros((B, 1), dtype=torch.bool, device=device)
            full_mask = torch.cat([global_mask, eff_comp_mask], dim=1)  # (B, K+1)
        else:
            full_mask = eff_comp_mask

        tokens = tokens.masked_fill(full_mask.unsqueeze(-1), 0.0)

        L = tokens.size(1)
        if self.use_rank_pe and self.rank_emb is not None:
            pos = torch.arange(L, device=device)
            tokens = tokens + self.rank_emb(pos).unsqueeze(0)

        v_id_tensor = torch.tensor(view_id, dtype=torch.long, device=device)
        tokens = tokens + self.view_emb(v_id_tensor).view(1, 1, -1)
        tokens = tokens.masked_fill(full_mask.unsqueeze(-1), 0.0)

        encoded = self.encoder(tokens, src_key_padding_mask=full_mask)
        h_t, attn_weights = self.pma(encoded, pad_mask=full_mask, view_id=view_id)
        z_t = F.normalize(self.proj_head(h_t), p=2, dim=-1)
        return h_t, z_t, attn_weights

    def forward(
        self,
        batch_view_indices: torch.Tensor,
        batch_pad_masks: torch.Tensor,
        all_compound_x: torch.Tensor,
        batch_global_norm_sp: Optional[torch.Tensor] = None,
        full_global_norm_sp: Optional[torch.Tensor] = None,
        batch_food_indices: Optional[torch.Tensor] = None,
        apply_dropout: bool = False,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Forward pass across all 4 taste views for a batch of foods."""
        global_tok: Optional[torch.Tensor] = None
        if self.use_global_token:
            if full_global_norm_sp is not None and batch_food_indices is not None:
                # Single GPU-resident sparse matmul: exact mean of projected x(c) across ALL c in C(f)
                proj_all = self.input_proj(all_compound_x)  # (V, d_model)
                global_tok = torch.sparse.mm(full_global_norm_sp, proj_all)[batch_food_indices]
            elif batch_global_norm_sp is not None:
                proj_all = self.input_proj(all_compound_x)
                global_tok = torch.sparse.mm(batch_global_norm_sp, proj_all)

        h_list, z_list, attn_list = [], [], []
        for t in range(4):
            idx_t = batch_view_indices[:, t, :]
            mask_t = batch_pad_masks[:, t, :]
            x_t = all_compound_x[idx_t]
            h_t, z_t, attn_t = self.encode_view(
                view_x=x_t,
                comp_pad_mask=mask_t,
                view_id=t,
                global_tok=global_tok,
                apply_dropout=apply_dropout,
            )
            h_list.append(h_t)
            z_list.append(z_t)
            attn_list.append(attn_t)
        return h_list, z_list, attn_list


class SetTransformerSingleView(nn.Module):
    """Permutation-invariant single-view Set Transformer baseline (NO rank PE, SimCLR dropout loss)."""

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.2,
        compound_dropout: float = 0.2,
        proj_dim: int = 64,
    ) -> None:
        super().__init__()
        self.compound_dropout = compound_dropout
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.pma = MaskedAttentionPooling(d_model=d_model, n_views=1)
        self.proj_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, proj_dim),
        )

    def forward_once(
        self,
        x: torch.Tensor,
        pad_mask: torch.Tensor,
        apply_dropout: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        eff_mask = apply_compound_dropout(
            pad_mask, p_drop=self.compound_dropout, training=apply_dropout
        )
        tokens = self.input_proj(x)
        tokens = tokens.masked_fill(eff_mask.unsqueeze(-1), 0.0)
        encoded = self.encoder(tokens, src_key_padding_mask=eff_mask)
        h, attn = self.pma(encoded, pad_mask=eff_mask, view_id=0)
        z = F.normalize(self.proj_head(h), p=2, dim=-1)
        return h, z, attn


@dataclass
class TransformerTrainResult:
    embeddings: np.ndarray  # (N, 512) or (N, 128)
    loss_history: list[float]
    attention_weights: Optional[np.ndarray] = None  # (N, 4, L) for MVC_TasteFormer
    view_indices: Optional[np.ndarray] = None  # (N, 4, K)
    view_pad_masks: Optional[np.ndarray] = None  # (N, 4, K)


def train_mvc_tasteformer(
    dataset: FoodDataset,
    mol_emb: np.ndarray,
    K: int = 64,
    use_global_token: bool = True,
    use_rank_pe: bool = True,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    tau: float = 0.1,
    device: Optional[str] = None,
    return_attention: bool = False,
) -> TransformerTrainResult:
    """Train MVC_TasteFormer (or ablation) strictly unsupervised and export 512D embeddings."""
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    comp_x_np = np.concatenate([mol_emb.astype(np.float32), dataset.taste_probs.astype(np.float32)], axis=1)
    all_compound_x = torch.from_numpy(comp_x_np).to(dev)
    in_dim = comp_x_np.shape[1]

    view_indices_np, view_pad_np = build_topk_view_tensors(dataset, K=K)
    view_indices_t = torch.from_numpy(view_indices_np).long().to(dev)
    view_pad_t = torch.from_numpy(view_pad_np).bool().to(dev)

    full_norm_sp = (
        build_row_normalized_sparse_tensor(dataset.presence_csr, dev)
        if use_global_token
        else None
    )
    N = dataset.n_foods

    model = MVCTasteFormer(
        in_dim=in_dim,
        K=K,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.2,
        compound_dropout=0.15,
        proj_dim=64,
        use_global_token=use_global_token,
        use_rank_pe=use_rank_pe,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    rng = np.random.default_rng(seed)
    loss_history: list[float] = []

    model.train()
    for epoch in range(epochs):
        perm = rng.permutation(N)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, N, batch_size):
            b_idx = perm[start : start + batch_size]
            if len(b_idx) < 2:
                continue
            b_idx_t = torch.from_numpy(b_idx).long().to(dev)

            optimizer.zero_grad(set_to_none=True)
            _, z_list, _ = model(
                batch_view_indices=view_indices_t[b_idx_t],
                batch_pad_masks=view_pad_t[b_idx_t],
                all_compound_x=all_compound_x,
                full_global_norm_sp=full_norm_sp,
                batch_food_indices=b_idx_t,
                apply_dropout=True,
            )

            loss = sum(symmetric_infonce_loss(z_list[a], z_list[b], tau=tau) for a, b in pairs) / len(pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        loss_history.append(avg_loss)
        if (epoch + 1) in {1, 25, 50, 100} or (epoch + 1) == epochs:
            logger.info(
                "MVC_TasteFormer(K=%d, global=%s, rankPE=%s, seed=%d) Epoch %3d/%d | loss=%.4f",
                K,
                use_global_token,
                use_rank_pe,
                seed,
                epoch + 1,
                epochs,
                avg_loss,
            )

    model.eval()
    all_embs = []
    all_attns = []
    with torch.inference_mode():
        for start in range(0, N, batch_size):
            b_idx = np.arange(start, min(start + batch_size, N))
            b_idx_t = torch.from_numpy(b_idx).long().to(dev)
            h_list, _, attn_list = model(
                batch_view_indices=view_indices_t[b_idx_t],
                batch_pad_masks=view_pad_t[b_idx_t],
                all_compound_x=all_compound_x,
                full_global_norm_sp=full_norm_sp,
                batch_food_indices=b_idx_t,
                apply_dropout=False,
            )
            h_norm = [F.normalize(h_t, p=2, dim=-1) for h_t in h_list]
            food_emb = torch.cat(h_norm, dim=-1)
            all_embs.append(food_emb.cpu().numpy())
            if return_attention:
                attn_stack = torch.stack(attn_list, dim=1).cpu().numpy()
                all_attns.append(attn_stack)

    embeddings = np.concatenate(all_embs, axis=0).astype(np.float32)
    assert embeddings.shape == (N, 512) and np.isfinite(embeddings).all()
    attn_arr = np.concatenate(all_attns, axis=0).astype(np.float32) if return_attention else None

    if dev.type == "cuda":
        del all_compound_x, view_indices_t, view_pad_t, full_norm_sp, model
        torch.cuda.empty_cache()

    return TransformerTrainResult(
        embeddings=embeddings,
        loss_history=loss_history,
        attention_weights=attn_arr,
        view_indices=view_indices_np if return_attention else None,
        view_pad_masks=view_pad_np if return_attention else None,
    )


def train_set_transformer_single_view(
    dataset: FoodDataset,
    mol_emb: np.ndarray,
    K: int = 64,
    seed: int = 42,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    tau: float = 0.1,
    device: Optional[str] = None,
) -> TransformerTrainResult:
    """Train SetTransformer_SingleView baseline with SimCLR two-subsample dropout contrastive loss."""
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    comp_x_np = np.concatenate([mol_emb.astype(np.float32), dataset.taste_probs.astype(np.float32)], axis=1)
    all_compound_x = torch.from_numpy(comp_x_np).to(dev)
    in_dim = comp_x_np.shape[1]

    idx_np, pad_np = build_singleview_topk_tensors(dataset, K=K)
    idx_t = torch.from_numpy(idx_np).long().to(dev)
    pad_t = torch.from_numpy(pad_np).bool().to(dev)
    N = dataset.n_foods

    model = SetTransformerSingleView(
        in_dim=in_dim,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256,
        dropout=0.2,
        compound_dropout=0.2,
        proj_dim=64,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    rng = np.random.default_rng(seed)
    loss_history: list[float] = []

    model.train()
    for epoch in range(epochs):
        perm = rng.permutation(N)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, N, batch_size):
            b_idx = perm[start : start + batch_size]
            if len(b_idx) < 2:
                continue
            b_idx_t = torch.from_numpy(b_idx).long().to(dev)
            x_b = all_compound_x[idx_t[b_idx_t]]
            m_b = pad_t[b_idx_t]

            optimizer.zero_grad(set_to_none=True)
            _, z1, _ = model.forward_once(x_b, m_b, apply_dropout=True)
            _, z2, _ = model.forward_once(x_b, m_b, apply_dropout=True)
            loss = symmetric_infonce_loss(z1, z2, tau=tau)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        avg_loss = epoch_loss / max(n_batches, 1)
        loss_history.append(avg_loss)
        if (epoch + 1) in {1, 25, 50, 100} or (epoch + 1) == epochs:
            logger.info(
                "SetTransformer_SingleView(K=%d, seed=%d) Epoch %3d/%d | loss=%.4f",
                K,
                seed,
                epoch + 1,
                epochs,
                avg_loss,
            )

    model.eval()
    all_embs = []
    with torch.inference_mode():
        for start in range(0, N, batch_size):
            b_idx = np.arange(start, min(start + batch_size, N))
            b_idx_t = torch.from_numpy(b_idx).long().to(dev)
            x_b = all_compound_x[idx_t[b_idx_t]]
            m_b = pad_t[b_idx_t]
            h, _, _ = model.forward_once(x_b, m_b, apply_dropout=False)
            all_embs.append(F.normalize(h, p=2, dim=-1).cpu().numpy())

    embeddings = np.concatenate(all_embs, axis=0).astype(np.float32)
    assert embeddings.shape == (N, 128) and np.isfinite(embeddings).all()
    if dev.type == "cuda":
        del all_compound_x, idx_t, pad_t, model
        torch.cuda.empty_cache()
    return TransformerTrainResult(embeddings=embeddings, loss_history=loss_history)


def run_all_transformer_experiments(
    dataset: FoodDataset,
    chemberta_emb: np.ndarray,
    molformer_emb: Optional[np.ndarray] = None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = 100,
    batch_size: int = 64,
    save_cache: bool = True,
    selected_variants: Optional[set[str]] = None,
) -> tuple[dict[tuple[str, str, int], np.ndarray], Optional[TransformerTrainResult]]:
    """Run all MVC-TasteFormer variants, ablations, and SetTransformer_SingleView across 5 seeds."""
    from food_embeddings.evaluation import export_top_attended_compounds

    results: dict[tuple[str, str, int], np.ndarray] = {}
    primary_interp_result: Optional[TransformerTrainResult] = None
    interp_csv = INTERPRETABILITY_DIR / "top_attended_compounds.csv"

    configs = [
        ("MVC_TasteFormer_K64", chemberta_emb, 64, True, True),
        ("MVC_TasteFormer_K128", chemberta_emb, 128, True, True),
        ("MVC_TasteFormer_NoGlobalTok", chemberta_emb, 64, False, True),
        ("MVC_TasteFormer_NoRankPE", chemberta_emb, 64, True, False),
    ]
    if molformer_emb is not None:
        configs.append(("MVC_TasteFormer_MoLFormer_K64", molformer_emb, 64, True, True))

    for variant, mol_e, K, use_global, use_rank_pe in configs:
        if selected_variants is not None and variant not in selected_variants:
            continue
        for seed in seeds:
            want_attn = (variant == "MVC_TasteFormer_K64" and seed == seeds[0] and not interp_csv.exists())
            cache_name = f"Transformer__{variant}__seed{seed}"
            cache_path = EMBEDDINGS_CACHE_DIR / f"{cache_name}.npz"
            if save_cache and cache_path.exists() and not want_attn:
                emb, fids = load_food_embedding(cache_name)
                if fids == dataset.food_ids:
                    results[("Transformer", variant, seed)] = emb
                    logger.info("Loaded cached %s", cache_name)
                    continue

            res = train_mvc_tasteformer(
                dataset=dataset,
                mol_emb=mol_e,
                K=K,
                use_global_token=use_global,
                use_rank_pe=use_rank_pe,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
                return_attention=want_attn,
            )
            if want_attn and res.attention_weights is not None:
                primary_interp_result = res
                export_top_attended_compounds(
                    dataset=dataset,
                    attention_weights=res.attention_weights,
                    view_indices=res.view_indices,
                    view_pad_masks=res.view_pad_masks,
                    use_global_token=True,
                    top_n=5,
                    out_path=interp_csv,
                )
            results[("Transformer", variant, seed)] = res.embeddings
            if save_cache:
                save_food_embedding(cache_name, res.embeddings, dataset.food_ids)

    if selected_variants is None or "SetTransformer_SingleView" in selected_variants:
        for seed in seeds:
            cache_name = f"Transformer__SetTransformer_SingleView__seed{seed}"
            cache_path = EMBEDDINGS_CACHE_DIR / f"{cache_name}.npz"
            if save_cache and cache_path.exists():
                emb, fids = load_food_embedding(cache_name)
                if fids == dataset.food_ids:
                    results[("Transformer", "SetTransformer_SingleView", seed)] = emb
                    logger.info("Loaded cached %s", cache_name)
                    continue

            res_sv = train_set_transformer_single_view(
                dataset=dataset,
                mol_emb=chemberta_emb,
                K=64,
                seed=seed,
                epochs=epochs,
                batch_size=batch_size,
            )
            results[("Transformer", "SetTransformer_SingleView", seed)] = res_sv.embeddings
            if save_cache:
                save_food_embedding(cache_name, res_sv.embeddings, dataset.food_ids)

    return results, primary_interp_result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MVC-TasteFormer and ablations.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-seeds", action="store_true", help="Train all 5 seeds (42..46).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--variants", nargs="+", default=None, help="Subset of variant names to run.")
    args = parser.parse_args()
    setup_logging()
    ds = load_dataset()
    from food_embeddings.encoders import get_chemberta_embeddings, get_molformer_embeddings

    chem = get_chemberta_embeddings(ds)
    molf = get_molformer_embeddings(ds)
    seeds = DEFAULT_SEEDS if args.all_seeds else (args.seed,)
    selected = set(args.variants) if args.variants else None
    run_all_transformer_experiments(
        ds, chem, molf, seeds=seeds, epochs=args.epochs, selected_variants=selected
    )


if __name__ == "__main__":
    main()
