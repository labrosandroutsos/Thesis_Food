"""Phase 3 models, clean leave-one-out (LOO) ablations, diagnostics, and controls.

All Phase 3 artifacts and caches are strictly isolated under `results/phase3/`.
Existing Phase 2 and Phase 2.5 files and caches are accessed strictly read-only.
All representations (TF-IDF SVD, 4-view controls, LOO Transformers) are fitted
strictly unsupervised with zero access to FlavorDB2 category labels.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

from food_embeddings.data import FoodDataset
from food_embeddings.idf_and_transformer import (
    PHASE2_REPRESENTATIVE_FOODS,
    build_idf_taste_topk_view_tensors,
    compute_smooth_idf,
)
from food_embeddings.transformer_v1 import build_topk_view_tensors
from food_embeddings.utils import (
    DEFAULT_SEEDS,
    EMBEDDINGS_CACHE_DIR,
    RESULTS_DIR,
    TASTE_NAMES,
    get_device,
    l2_normalize,
    set_global_seed,
)

logger = logging.getLogger(__name__)

# Strictly isolated Phase 3 directories
PHASE3_DIR = RESULTS_DIR / "phase3"
PHASE3_EMBEDDINGS_DIR = PHASE3_DIR / "cache" / "food_embeddings"
PHASE3_EVAL_PARTS_DIR = PHASE3_DIR / "cache" / "eval_parts"
PHASE3_AMI_PARTS_DIR = PHASE3_DIR / "cache" / "ami_parts"
PHASE3_META_DIR = PHASE3_DIR / "cache" / "meta"

# Read-only Phase 2 & 2.5 cache locations (unified under results/cache/food_embeddings)
PHASE2_EMBEDDINGS_DIR = EMBEDDINGS_CACHE_DIR
PHASE2_5_EMBEDDINGS_DIR = RESULTS_DIR / "phase2_5" / "cache" / "food_embeddings"

# Singleton foods originally merged into parent FlavorDB2 classes
SINGLETON_FOOD_NAMES = ("Asparagus", "Elderberry", "Vanilla", "Eggs")
TINY_CLASS_NAMES = ("Essential Oil", "Maize", "Seed")


def ensure_phase3_dirs(base_dir: Path = PHASE3_DIR) -> None:
    """Create strictly isolated Phase 3 output and cache directories."""
    for d in (
        base_dir,
        base_dir / "cache" / "food_embeddings",
        base_dir / "cache" / "eval_parts",
        base_dir / "cache" / "ami_parts",
        base_dir / "cache" / "meta",
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_phase3_embedding(
    name: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    meta: Optional[dict] = None,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
) -> Path:
    """Save aligned food embedding matrix into Phase 3 isolated cache directory."""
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


def load_phase3_embedding(
    name: str,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
) -> tuple[np.ndarray, list[str]]:
    """Load cached food embedding matrix and food_ids from a cache directory."""
    path = cache_dir / f"{name}.npz"
    data = np.load(path, allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]


def load_any_cached_embedding(stem: str) -> tuple[np.ndarray, list[str]]:
    """Load an embedding .npz read-only from Phase 2, Phase 2.5, or Phase 3 cache."""
    for d in (PHASE3_EMBEDDINGS_DIR, PHASE2_5_EMBEDDINGS_DIR, PHASE2_EMBEDDINGS_DIR):
        p = d / f"{stem}.npz"
        if p.exists():
            return load_phase3_embedding(stem, cache_dir=d)
    raise FileNotFoundError(f"Embedding cache not found in Phase 2/2.5/3 for {stem}")


# ---------------------------------------------------------------------------
# Block 3: Clean One-Factor-At-A-Time (LOO) MVC-TasteFormer Ablations
# ---------------------------------------------------------------------------


class MVCTasteFormerLOO(nn.Module):
    """Unified ungated MVC-TasteFormer supporting clean 1-factor-at-a-time LOO ablations.

    Anchor Primary (`MVC_Primary` = `MVC_TasteFormer_v2_NoGate_d256`):
      - d_h = 64 (output 256D)
      - use_idf_input = True ([e_mol || p(c) || idf_z(c)])
      - use_rank_pe = False (permutation-invariant)
      - pooling_mode = "scaled_cosine" (learnable s_t in [1, 15], init 5.0)
      - MoLFormer-XL backbone (768D)

    Clean LOO single-factor switches:
      - d_h in {32, 128}
      - use_idf_input = False (paired with raw p_t top-K selection)
      - pooling_mode in {"dot_unscaled", "dot_temp_matched"}
      - use_rank_pe = True (learnable rank PE nn.Embedding(K, d_h))
      - backbone = ChemBERTa-2 (384D)
    """

    VALID_POOLING_MODES = ("scaled_cosine", "dot_unscaled", "dot_temp_matched")

    def __init__(
        self,
        d_mol: int,
        d_h: int = 64,
        K: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.2,
        proj_dim: int = 64,
        use_idf_input: bool = True,
        use_rank_pe: bool = False,
        pooling_mode: str = "scaled_cosine",
        init_scale: float = 5.0,
        min_scale: float = 1.0,
        max_scale: float = 15.0,
    ) -> None:
        super().__init__()
        if pooling_mode not in self.VALID_POOLING_MODES:
            raise ValueError(f"Unknown pooling_mode={pooling_mode!r}; expected one of {self.VALID_POOLING_MODES}")

        self.d_mol = d_mol
        self.d_h = d_h
        self.K = K
        self.use_idf_input = use_idf_input
        self.use_rank_pe = use_rank_pe
        self.pooling_mode = pooling_mode
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)

        in_dim = d_mol + (5 if use_idf_input else 4)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_h),
            nn.LayerNorm(d_h),
            nn.GELU(),
        )
        self.view_embed = nn.Embedding(4, d_h)
        if use_rank_pe:
            self.rank_pe = nn.Embedding(K, d_h)
        else:
            self.rank_pe = None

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

        self.view_queries = nn.Parameter(torch.randn(4, d_h) * 0.02)
        if pooling_mode in ("scaled_cosine", "dot_temp_matched"):
            self.view_log_scales = nn.Parameter(torch.full((4,), math.log(float(init_scale))))
        else:
            self.register_parameter("view_log_scales", None)

        self.proj_head = nn.Sequential(
            nn.Linear(d_h, d_h),
            nn.ReLU(),
            nn.Linear(d_h, proj_dim),
        )

    def get_scales(self) -> torch.Tensor:
        """Return clamped per-view scales s_t in [min_scale, max_scale] (or ones for unscaled dot PMA)."""
        if self.view_log_scales is None:
            return torch.ones(4, device=self.view_queries.device, dtype=self.view_queries.dtype)
        return torch.clamp(torch.exp(self.view_log_scales), min=self.min_scale, max=self.max_scale)

    def forward_view(
        self,
        view_x: torch.Tensor,
        pad_mask: torch.Tensor,
        view_id: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode one taste view for a batch of foods.

        Args:
            view_x: (B, K, in_dim)
            pad_mask: (B, K) bool, True = padded / dropped
            view_id: int in {0, 1, 2, 3}

        Returns:
            h_t: (B, d_h) pre-L2-norm view representation
            z_t: (B, proj_dim) L2-normalized contrastive projection
            attn_weights: (B, K) attention weights (strictly 0.0 at padded positions)
        """
        B, K, _ = view_x.shape
        device = view_x.device

        x_proj = self.input_proj(view_x)  # (B, K, d_h)
        v_emb = self.view_embed(torch.tensor(view_id, device=device, dtype=torch.long))
        tokens = x_proj + v_emb.view(1, 1, self.d_h)

        if self.rank_pe is not None:
            pos = torch.arange(K, device=device, dtype=torch.long)
            tokens = tokens + self.rank_pe(pos).unsqueeze(0)

        tokens = tokens.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        H = self.encoder(tokens, src_key_padding_mask=pad_mask)  # (B, K, d_h)

        q_t = self.view_queries[view_id]  # (d_h,)
        if self.pooling_mode == "scaled_cosine":
            s_t = self.get_scales()[view_id]
            q_norm = torch.linalg.vector_norm(q_t)
            H_norm = torch.linalg.vector_norm(H, dim=-1)
            cos_sim = torch.einsum("bkd,d->bk", H, q_t) / (q_norm * H_norm + 1e-8)
            logits = s_t * cos_sim
        elif self.pooling_mode == "dot_unscaled":
            logits = torch.einsum("bkd,d->bk", H, q_t) / math.sqrt(float(self.d_h))
        else:  # dot_temp_matched
            s_t = self.get_scales()[view_id]
            logits = s_t * (torch.einsum("bkd,d->bk", H, q_t) / math.sqrt(float(self.d_h)))

        logits = logits.masked_fill(pad_mask, -1e9)
        attn_weights = torch.softmax(logits, dim=-1)
        attn_weights = attn_weights.masked_fill(pad_mask, 0.0)
        attn_sum = attn_weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        attn_weights = attn_weights / attn_sum

        h_t = torch.einsum("bk,bkd->bd", attn_weights, H)
        z_t = F.normalize(self.proj_head(h_t), p=2, dim=-1, eps=1e-8)
        return h_t, z_t, attn_weights


def _symmetric_infonce_loss(z_a: torch.Tensor, z_b: torch.Tensor, tau: float = 0.1) -> torch.Tensor:
    B = z_a.shape[0]
    logits = (z_a @ z_b.T) / tau
    targets = torch.arange(B, device=z_a.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


def _apply_seq_dropout(
    view_indices_batch: torch.Tensor,
    view_pad_batch: torch.Tensor,
    p_drop: float,
) -> torch.Tensor:
    """Apply independent stochastic compound dropout on top-K sequence, keeping >= 1 valid token."""
    B, K = view_indices_batch.shape
    device = view_indices_batch.device
    valid_orig = ~view_pad_batch
    keep = torch.rand((B, K), device=device) >= p_drop
    valid_after = valid_orig & keep

    # Ensure every non-empty food keeps at least 1 valid compound
    non_empty = valid_orig.any(dim=1)
    empty_after = non_empty & (~valid_after.any(dim=1))
    if empty_after.any():
        first_valid = valid_orig.float().argmax(dim=1)
        row_ids = torch.nonzero(empty_after, as_tuple=False).squeeze(-1)
        valid_after[row_ids, first_valid[row_ids]] = True
    return ~valid_after


@dataclass
class MVCLOOResult:
    embeddings: np.ndarray  # (N, 4 * d_h), float32, per-view L2-normalized
    attention_weights: np.ndarray  # (N, 4, K), float32
    view_indices: np.ndarray  # (N, 4, K), int64
    view_pad_masks: np.ndarray  # (N, 4, K), bool
    learned_scales: np.ndarray  # (4,), float32
    final_loss: float
    model: Optional[MVCTasteFormerLOO] = None


def infer_mvc_loo_embeddings(
    model: MVCTasteFormerLOO,
    comp_feats_np: np.ndarray,
    view_indices: np.ndarray,
    view_pad_masks: np.ndarray,
    batch_size: int = 64,
    device: Optional[torch.device] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic inference on arbitrary (view_indices, view_pad_masks); handles all-padded foods cleanly."""
    dev = device or next(model.parameters()).device
    N, _, K = view_indices.shape
    d_h = model.d_h

    comp_feats_gpu = torch.from_numpy(comp_feats_np.astype(np.float32)).to(dev)
    view_idx_gpu = torch.from_numpy(view_indices).to(dev)
    view_pad_gpu = torch.from_numpy(view_pad_masks).to(dev)

    all_h = np.zeros((N, 4 * d_h), dtype=np.float32)
    all_attn = np.zeros((N, 4, K), dtype=np.float32)

    model.eval()
    with torch.no_grad():
        for start in range(0, N, batch_size):
            end = min(N, start + batch_size)
            b_t = torch.arange(start, end, device=dev, dtype=torch.long)
            h_blocks = []
            for t in range(4):
                c_idx = view_idx_gpu[b_t, t]
                pad_m = view_pad_gpu[b_t, t]
                vx = comp_feats_gpu[c_idx]

                # Guard completely empty foods (e.g., high OOV holdout): temporarily unmask pos 0 then zero output
                all_padded = pad_m.all(dim=1)
                safe_pad = pad_m.clone()
                if all_padded.any():
                    safe_pad[all_padded, 0] = False

                h_t, _, attn_t = model.forward_view(vx, safe_pad, view_id=t)
                h_t_l2 = F.normalize(h_t, p=2, dim=-1, eps=1e-12)
                if all_padded.any():
                    h_t_l2[all_padded] = 0.0
                    attn_t[all_padded] = 0.0

                h_blocks.append(h_t_l2.cpu().numpy())
                all_attn[start:end, t, :] = attn_t.cpu().numpy()
            all_h[start:end, :] = np.concatenate(h_blocks, axis=1)

    return all_h, all_attn


def train_mvc_loo(
    dataset: FoodDataset,
    mol_embeddings: np.ndarray,
    idf: Optional[np.ndarray] = None,
    idf_z: Optional[np.ndarray] = None,
    view_indices: Optional[np.ndarray] = None,
    view_pad_masks: Optional[np.ndarray] = None,
    K: int = 64,
    d_h: int = 64,
    use_idf_input: bool = True,
    use_rank_pe: bool = False,
    pooling_mode: str = "scaled_cosine",
    p_drop: float = 0.20,
    tau: float = 0.1,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    seed: int = 42,
    device: Optional[str] = None,
    return_model: bool = False,
) -> MVCLOOResult:
    """Train an ungated MVCTasteFormerLOO variant strictly unsupervised."""
    set_global_seed(seed)
    dev = torch.device(device or get_device(prefer_gpu=True))

    N = dataset.n_foods
    V, d_mol = mol_embeddings.shape

    if view_indices is None or view_pad_masks is None:
        if use_idf_input:
            assert idf is not None and idf_z is not None, "idf and idf_z required when use_idf_input=True"
            view_indices, view_pad_masks = build_idf_taste_topk_view_tensors(dataset, idf, K=K)
        else:
            view_indices, view_pad_masks = build_topk_view_tensors(dataset, K=K)

    if use_idf_input:
        assert idf_z is not None
        comp_feats_np = np.concatenate(
            [
                mol_embeddings.astype(np.float32),
                dataset.taste_probs.astype(np.float32),
                idf_z.astype(np.float32)[:, None],
            ],
            axis=1,
        )
    else:
        comp_feats_np = np.concatenate(
            [
                mol_embeddings.astype(np.float32),
                dataset.taste_probs.astype(np.float32),
            ],
            axis=1,
        )

    comp_feats_gpu = torch.from_numpy(comp_feats_np).to(dev)
    view_idx_gpu = torch.from_numpy(view_indices).to(dev)
    view_pad_gpu = torch.from_numpy(view_pad_masks).to(dev)

    # Identify foods with >= 1 valid compound (for OOV high-holdout robustness)
    valid_food_mask = ~view_pad_masks[:, 0, :].all(axis=1)
    valid_food_indices = np.flatnonzero(valid_food_mask)

    model = MVCTasteFormerLOO(
        d_mol=d_mol,
        d_h=d_h,
        K=K,
        n_layers=2,
        n_heads=4,
        dropout=0.2,
        proj_dim=64,
        use_idf_input=use_idf_input,
        use_rank_pe=use_rank_pe,
        pooling_mode=pooling_mode,
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    rng = np.random.default_rng(seed)

    view_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    final_loss = 0.0

    model.train()
    for _epoch in range(epochs):
        perm = rng.permutation(valid_food_indices)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, len(perm), batch_size):
            batch_np = perm[start : start + batch_size]
            if len(batch_np) < 2:
                continue
            b_t = torch.from_numpy(batch_np).to(dev, dtype=torch.long)

            optimizer.zero_grad(set_to_none=True)
            z_views = []
            for t in range(4):
                c_idx = view_idx_gpu[b_t, t]
                pad_orig = view_pad_gpu[b_t, t]
                pad_drop = _apply_seq_dropout(c_idx, pad_orig, p_drop=p_drop)
                vx = comp_feats_gpu[c_idx]
                _, z_t, _ = model.forward_view(vx, pad_drop, view_id=t)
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

    all_h, all_attn = infer_mvc_loo_embeddings(
        model=model,
        comp_feats_np=comp_feats_np,
        view_indices=view_indices,
        view_pad_masks=view_pad_masks,
        batch_size=batch_size,
        device=dev,
    )
    scales_np = model.get_scales().detach().cpu().numpy().astype(np.float32)

    return MVCLOOResult(
        embeddings=all_h,
        attention_weights=all_attn,
        view_indices=view_indices,
        view_pad_masks=view_pad_masks,
        learned_scales=scales_np,
        final_loss=final_loss,
        model=model if return_model else None,
    )


def _compute_rep_food_attention_stats(
    dataset: FoodDataset,
    attention_weights: np.ndarray,
    view_pad_masks: np.ndarray,
) -> dict[str, float]:
    """Compute top-1 attention weight (mean/median/max) and normalized entropy on the 16 representative foods."""
    fid_to_idx = {fid: i for i, fid in enumerate(dataset.food_ids)}
    rep_indices = [fid_to_idx[f] for f in PHASE2_REPRESENTATIVE_FOODS if f in fid_to_idx]
    if len(rep_indices) < 8:
        rep_indices = list(range(min(16, dataset.n_foods)))

    top1_list: list[float] = []
    ent_list: list[float] = []
    for f_idx in rep_indices:
        for t in range(4):
            pad = view_pad_masks[f_idx, t]
            valid_pos = np.flatnonzero(~pad)
            n_valid = len(valid_pos)
            if n_valid == 0:
                continue
            w = attention_weights[f_idx, t, valid_pos].astype(np.float64)
            top1_list.append(float(w.max()))
            if n_valid > 1:
                h = float(-np.sum(w * np.log(np.clip(w, 1e-12, 1.0))))
                ent_list.append(float(h / np.log(float(n_valid))))
            else:
                ent_list.append(0.0)

    return {
        "n_food_view_pairs": len(top1_list),
        "top1_attn_mean": float(np.mean(top1_list)),
        "top1_attn_median": float(np.median(top1_list)),
        "top1_attn_max": float(np.max(top1_list)),
        "norm_entropy_mean": float(np.mean(ent_list)),
        "norm_entropy_median": float(np.median(ent_list)),
    }


def run_all_loo_ablations_and_temp_audit(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    chemberta_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    epochs: int = 100,
    batch_size: int = 64,
    save_cache: bool = True,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
    meta_dir: Path = PHASE3_META_DIR,
    audit_out_path: Path = PHASE3_DIR / "attention_temp_audit.csv",
) -> tuple[dict[tuple[str, str, int], np.ndarray], pd.DataFrame]:
    """Train/load all 7 clean LOO variants (x 5 seeds = 35 models) + temperature audit."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    # 7 single-factor LOO ablations anchored on MVC_Primary (MVC_TasteFormer_v2_NoGate_d256)
    loo_specs = [
        # (variant_name, mol_emb, d_h, use_idf_input, use_rank_pe, pooling_mode)
        ("MVC_LOO_d128", molformer_emb, 32, True, False, "scaled_cosine"),
        ("MVC_LOO_d512", molformer_emb, 128, True, False, "scaled_cosine"),
        ("MVC_LOO_RawP", molformer_emb, 64, False, False, "scaled_cosine"),
        ("MVC_LOO_DotPMA_Unscaled", molformer_emb, 64, True, False, "dot_unscaled"),
        ("MVC_LOO_DotPMA_TempMatched", molformer_emb, 64, True, False, "dot_temp_matched"),
        ("MVC_LOO_PlusRankPE", molformer_emb, 64, True, True, "scaled_cosine"),
        ("MVC_LOO_ChemBERTa", chemberta_emb, 64, True, False, "scaled_cosine"),
    ]

    temp_audit_variants = {"MVC_LOO_DotPMA_Unscaled", "MVC_LOO_DotPMA_TempMatched"}
    results: dict[tuple[str, str, int], np.ndarray] = {}
    audit_rows: list[dict] = []

    for var_name, mol_e, d_h, use_idf_in, use_rpe, pool_mode in loo_specs:
        for seed in seeds:
            stem = f"Transformer__{var_name}__seed{seed}"
            emb_path = cache_dir / f"{stem}.npz"
            meta_path = meta_dir / f"{stem}_audit.npz"

            if save_cache and emb_path.exists() and (var_name not in temp_audit_variants or meta_path.exists()):
                emb, fids = load_phase3_embedding(stem, cache_dir=cache_dir)
                assert fids == dataset.food_ids, f"food_id mismatch in {stem}"
                results[("Transformer", var_name, seed)] = emb
                if var_name in temp_audit_variants and meta_path.exists():
                    mdata = np.load(meta_path, allow_pickle=True)
                    scales = mdata["learned_scales"]
                    audit_rows.append(
                        {
                            "variant": var_name,
                            "pooling_mode": pool_mode,
                            "seed": int(seed),
                            "s_bitter": float(scales[0]),
                            "s_sweet": float(scales[1]),
                            "s_umami": float(scales[2]),
                            "s_other": float(scales[3]),
                            "s_mean": float(np.mean(scales)),
                            "n_food_view_pairs": int(mdata["n_food_view_pairs"]),
                            "top1_attn_mean": float(mdata["top1_attn_mean"]),
                            "top1_attn_median": float(mdata["top1_attn_median"]),
                            "top1_attn_max": float(mdata["top1_attn_max"]),
                            "norm_entropy_mean": float(mdata["norm_entropy_mean"]),
                            "norm_entropy_median": float(mdata["norm_entropy_median"]),
                        }
                    )
                logger.info("Loaded cached %s (shape=%s)", stem, emb.shape)
                continue

            logger.info(
                "Training %s (d_h=%d, idf=%s, rankPE=%s, pool=%s, seed=%d)...",
                var_name, d_h, use_idf_in, use_rpe, pool_mode, seed,
            )
            res = train_mvc_loo(
                dataset=dataset,
                mol_embeddings=mol_e,
                idf=idf if use_idf_in else None,
                idf_z=idf_z if use_idf_in else None,
                K=64,
                d_h=d_h,
                use_idf_input=use_idf_in,
                use_rank_pe=use_rpe,
                pooling_mode=pool_mode,
                p_drop=0.20,
                tau=0.1,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
            )
            logger.info(
                "Finished %s seed=%d | loss=%.4f | scales=%s",
                var_name, seed, res.final_loss, np.round(res.learned_scales, 3).tolist(),
            )
            results[("Transformer", var_name, seed)] = res.embeddings
            if save_cache:
                save_phase3_embedding(
                    stem,
                    res.embeddings,
                    dataset.food_ids,
                    meta={"final_loss": res.final_loss, "learned_scales": res.learned_scales},
                    cache_dir=cache_dir,
                )

            if var_name in temp_audit_variants:
                stats = _compute_rep_food_attention_stats(
                    dataset, res.attention_weights, res.view_pad_masks
                )
                np.savez_compressed(
                    meta_path,
                    learned_scales=res.learned_scales,
                    **stats,
                )
                audit_rows.append(
                    {
                        "variant": var_name,
                        "pooling_mode": pool_mode,
                        "seed": int(seed),
                        "s_bitter": float(res.learned_scales[0]),
                        "s_sweet": float(res.learned_scales[1]),
                        "s_umami": float(res.learned_scales[2]),
                        "s_other": float(res.learned_scales[3]),
                        "s_mean": float(np.mean(res.learned_scales)),
                        **stats,
                    }
                )

    # Also log attention sharpness & learned s_t for MVC_Primary (ScaledCosinePMA, 5 seeds)
    # Does NOT overwrite Phase 2.5 cache; caches only the audit metadata in results/phase3/cache/meta/.
    for seed in seeds:
        meta_path = meta_dir / f"Transformer__MVC_Primary_ScaledCosine__seed{seed}_audit.npz"
        if meta_path.exists():
            mdata = np.load(meta_path, allow_pickle=True)
            scales = mdata["learned_scales"]
            audit_rows.append(
                {
                    "variant": "MVC_TasteFormer_v2_NoGate_d256",
                    "pooling_mode": "scaled_cosine",
                    "seed": int(seed),
                    "s_bitter": float(scales[0]),
                    "s_sweet": float(scales[1]),
                    "s_umami": float(scales[2]),
                    "s_other": float(scales[3]),
                    "s_mean": float(np.mean(scales)),
                    "n_food_view_pairs": int(mdata["n_food_view_pairs"]),
                    "top1_attn_mean": float(mdata["top1_attn_mean"]),
                    "top1_attn_median": float(mdata["top1_attn_median"]),
                    "top1_attn_max": float(mdata["top1_attn_max"]),
                    "norm_entropy_mean": float(mdata["norm_entropy_mean"]),
                    "norm_entropy_median": float(mdata["norm_entropy_median"]),
                }
            )
        else:
            logger.info("Running attention/temperature audit for MVC_Primary (NoGate, seed=%d)...", seed)
            res_p = train_mvc_loo(
                dataset=dataset,
                mol_embeddings=molformer_emb,
                idf=idf,
                idf_z=idf_z,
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
            )
            stats = _compute_rep_food_attention_stats(
                dataset, res_p.attention_weights, res_p.view_pad_masks
            )
            np.savez_compressed(
                meta_path,
                learned_scales=res_p.learned_scales,
                **stats,
            )
            audit_rows.append(
                {
                    "variant": "MVC_TasteFormer_v2_NoGate_d256",
                    "pooling_mode": "scaled_cosine",
                    "seed": int(seed),
                    "s_bitter": float(res_p.learned_scales[0]),
                    "s_sweet": float(res_p.learned_scales[1]),
                    "s_umami": float(res_p.learned_scales[2]),
                    "s_other": float(res_p.learned_scales[3]),
                    "s_mean": float(np.mean(res_p.learned_scales)),
                    **stats,
                }
            )

    df_audit = pd.DataFrame(audit_rows).sort_values(["variant", "seed"]).reset_index(drop=True)
    audit_out_path.parent.mkdir(parents=True, exist_ok=True)
    df_audit.to_csv(audit_out_path, index=False)
    logger.info("Saved attention temperature audit (%d rows) to %s", len(df_audit), audit_out_path)
    return results, df_audit


# ---------------------------------------------------------------------------
# Block 3.2: Inter-View Jaccard Overlap Audit across |C(f)| Strata
# ---------------------------------------------------------------------------


def run_interview_jaccard_audit(
    dataset: FoodDataset,
    idf: np.ndarray,
    K: int = 64,
    out_path: Path = PHASE3_DIR / "interview_jaccard_audit.csv",
) -> pd.DataFrame:
    """Compute exact pairwise Jaccard overlap across the 6 taste-view pairs for top-K=64 sets."""
    idx_idf, pad_idf = build_idf_taste_topk_view_tensors(dataset, idf, K=K)
    idx_raw, pad_raw = build_topk_view_tensors(dataset, K=K)

    counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.int64)
    strata_defs = [
        ("all", np.ones(dataset.n_foods, dtype=bool)),
        ("<=64", counts <= 64),
        ("65-500", (counts >= 65) & (counts <= 500)),
        ("501-4076", (counts >= 501) & (counts <= 4076)),
        (">4076", counts > 4076),
    ]
    view_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]

    rows: list[dict] = []
    for sel_name, idx_arr, pad_arr in (
        ("idf_x_taste", idx_idf, pad_idf),
        ("raw_p", idx_raw, pad_raw),
    ):
        # Per-food, per-pair Jaccard (N, 6)
        jacc = np.zeros((dataset.n_foods, 6), dtype=np.float64)
        for i in range(dataset.n_foods):
            sets = [set(idx_arr[i, t, ~pad_arr[i, t]].tolist()) for t in range(4)]
            for p_i, (a, b) in enumerate(view_pairs):
                union_len = len(sets[a] | sets[b])
                jacc[i, p_i] = (len(sets[a] & sets[b]) / float(union_len)) if union_len > 0 else 1.0

        food_mean_jacc = jacc.mean(axis=1)
        exact_100 = np.all(np.isclose(jacc, 1.0, atol=1e-12), axis=1)

        for stratum_name, mask in strata_defs:
            n_s = int(mask.sum())
            if n_s == 0:
                continue
            sub_j = jacc[mask]
            sub_food_j = food_mean_jacc[mask]
            sub_100 = exact_100[mask]
            row = {
                "selection_mode": sel_name,
                "stratum": stratum_name,
                "n_foods": n_s,
                "pct_foods": 100.0 * n_s / float(dataset.n_foods),
                "mean_jaccard": float(sub_j.mean()),
                "median_jaccard": float(np.median(sub_j)),
                "food_mean_jaccard_std": float(sub_food_j.std(ddof=1)) if n_s > 1 else 0.0,
                "n_exact_100pct_overlap": int(sub_100.sum()),
                "pct_exact_100pct_overlap": 100.0 * float(sub_100.mean()),
            }
            for p_i, (a, b) in enumerate(view_pairs):
                pair_col = f"mean_{TASTE_NAMES[a]}_{TASTE_NAMES[b]}"
                row[pair_col] = float(sub_j[:, p_i].mean())
            rows.append(row)

    df = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Saved inter-view Jaccard overlap audit (%d rows) to %s", len(df), out_path)
    return df


# ---------------------------------------------------------------------------
# Block 4.1: Low-Dimensional TF-IDF SVD Boundary Check (6 deterministic models)
# ---------------------------------------------------------------------------


def build_lowdim_tfidf_boundary_models(
    dataset: FoodDataset,
    idf: np.ndarray,
    dims: tuple[int, ...] = (30, 50, 75),
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build TFIDF_SVD_d{30,50,75} and TasteWeighted_TFIDF_SVD_d{30,50,75} strictly unsupervised."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Plain TF-IDF + SVD
    tfidf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
    X_tfidf = tfidf.fit_transform(dataset.presence_csr)
    for d in dims:
        var = f"TFIDF_SVD_d{d}"
        stem = f"Baseline__{var}__seed{seed}"
        if save_cache and (cache_dir / f"{stem}.npz").exists():
            Z, fids = load_phase3_embedding(stem, cache_dir=cache_dir)
            assert fids == dataset.food_ids
            outputs[("Baseline", var, seed)] = Z
            continue
        eff_d = min(d, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_d, random_state=seed)
        Z = svd.fit_transform(X_tfidf).astype(np.float32)
        outputs[("Baseline", var, seed)] = Z
        if save_cache:
            save_phase3_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
        logger.info("Built Baseline::%s shape=%s (var=%.4f)", var, Z.shape, float(svd.explained_variance_ratio_.sum()))

    # 2. Taste-Weighted TF-IDF + SVD
    X_bin = dataset.presence_csr.astype(np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    tp_64 = dataset.taste_probs.astype(np.float64)
    view_mats = []
    for t in range(4):
        M_t = X_bin.multiply(idf_64 * tp_64[:, t]).tocsr()
        M_t = normalize(M_t, norm="l2", axis=1)
        view_mats.append(M_t)
    M_stacked = sparse.hstack(view_mats, format="csr")

    for d in dims:
        var = f"TasteWeighted_TFIDF_SVD_d{d}"
        stem = f"Baseline__{var}__seed{seed}"
        if save_cache and (cache_dir / f"{stem}.npz").exists():
            Z, fids = load_phase3_embedding(stem, cache_dir=cache_dir)
            assert fids == dataset.food_ids
            outputs[("Baseline", var, seed)] = Z
            continue
        eff_d = min(d, M_stacked.shape[0] - 1, M_stacked.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_d, random_state=seed)
        Z = svd.fit_transform(M_stacked).astype(np.float32)
        outputs[("Baseline", var, seed)] = Z
        if save_cache:
            save_phase3_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
        logger.info("Built Baseline::%s shape=%s (var=%.4f)", var, Z.shape, float(svd.explained_variance_ratio_.sum()))

    return outputs


# ---------------------------------------------------------------------------
# Block 4.2: Annotation Density 1D Sanity Check & Subsampled Control
# ---------------------------------------------------------------------------


def build_annotation_density_1d(
    dataset: FoodDataset,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Single scalar feature log(1 + |C(f)|) of shape (N, 1)."""
    counts = np.array([len(fc) for fc in dataset.food_compounds], dtype=np.float32)
    X_1d = np.log1p(counts)[:, None]
    var = "AnnotationDensity_1D"
    if save_cache:
        save_phase3_embedding(f"Baseline__{var}__seed{seed}", X_1d, dataset.food_ids, cache_dir=cache_dir)
    logger.info("Built Baseline::%s shape=%s (min=%.3f, max=%.3f)", var, X_1d.shape, float(X_1d.min()), float(X_1d.max()))
    return {("Baseline", var, seed): X_1d}


def build_subsampled_dataset(
    dataset: FoodDataset,
    max_compounds: int = 200,
    seed: int = 42,
) -> FoodDataset:
    """Uniformly cap every food with |C(f)| > max_compounds to exact M=max_compounds without replacement."""
    rng = np.random.default_rng(seed)
    N = dataset.n_foods
    V = dataset.n_compounds

    sub_food_compounds: list[np.ndarray] = []
    rows_l = []
    cols_l = []
    for i, fc in enumerate(dataset.food_compounds):
        if len(fc) > max_compounds:
            chosen = np.sort(rng.choice(fc, size=max_compounds, replace=False)).astype(np.int32)
        else:
            chosen = fc.astype(np.int32, copy=True)
        sub_food_compounds.append(chosen)
        rows_l.append(np.full(len(chosen), i, dtype=np.int32))
        cols_l.append(chosen)

    r_arr = np.concatenate(rows_l)
    c_arr = np.concatenate(cols_l)
    data_arr = np.ones(len(r_arr), dtype=np.float32)
    sub_csr = sparse.csr_matrix((data_arr, (r_arr, c_arr)), shape=(N, V), dtype=np.float32)

    return FoodDataset(
        food_ids=list(dataset.food_ids),
        food_names_raw=list(dataset.food_names_raw),
        categories=list(dataset.categories),
        label_names=list(dataset.label_names),
        y_true=dataset.y_true.copy(),
        compound_ids=list(dataset.compound_ids),
        compound_names=list(dataset.compound_names),
        parent_smiles=list(dataset.parent_smiles),
        taste_probs=dataset.taste_probs.copy(),
        presence_csr=sub_csr,
        food_compounds=sub_food_compounds,
    )


# ---------------------------------------------------------------------------
# Block 4.3: Matched-Dimension 4-View Non-Taste Controls on Frozen MoLFormer-XL
# ---------------------------------------------------------------------------


def compute_random_4simplex(n_compounds: int, seed: int) -> np.ndarray:
    """Sample fixed random 4-simplex r(c) ~ Dirichlet(1, 1, 1, 1) of shape (V, 4)."""
    rng = np.random.default_rng(seed)
    R = rng.dirichlet(np.ones(4, dtype=np.float64), size=n_compounds).astype(np.float64)
    assert np.isfinite(R).all() and (R > 0.0).all()
    assert np.allclose(R.sum(axis=1), 1.0, atol=1e-6)
    return R.astype(np.float32)


def compute_physchem_4simplex(
    parent_smiles: list[str],
    cache_path: Optional[Path] = PHASE3_DIR / "cache" / "physchem_4simplex.npz",
) -> np.ndarray:
    """Compute 4 standard RDKit descriptors (MolWt, MolLogP, TPSA, HBD+HBA), z-score, row-softmax -> (V, 4)."""
    V = len(parent_smiles)
    if cache_path is not None and cache_path.exists():
        data = np.load(cache_path)
        Q = data["simplex"].astype(np.float32)
        if Q.shape == (V, 4):
            return Q

    raw = np.zeros((V, 4), dtype=np.float64)
    for i, smi in enumerate(parent_smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi!r}")
        raw[i, 0] = float(Descriptors.MolWt(mol))
        raw[i, 1] = float(Crippen.MolLogP(mol))
        raw[i, 2] = float(rdMolDescriptors.CalcTPSA(mol))
        raw[i, 3] = float(rdMolDescriptors.CalcNumHBD(mol) + rdMolDescriptors.CalcNumHBA(mol))

    mean = raw.mean(axis=0, keepdims=True)
    std = raw.std(axis=0, keepdims=True) + 1e-8
    Z = (raw - mean) / std
    Z_shift = Z - Z.max(axis=1, keepdims=True)
    exp_z = np.exp(Z_shift)
    Q = (exp_z / exp_z.sum(axis=1, keepdims=True)).astype(np.float64)

    assert np.isfinite(Q).all() and (Q > 0.0).all(), "PhysChem 4-simplex must be finite & strictly positive!"
    assert np.allclose(Q.sum(axis=1), 1.0, atol=1e-6), "PhysChem 4-simplex rows must sum to 1.0!"

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, simplex=Q.astype(np.float32), raw_descriptors=raw.astype(np.float32))
    return Q.astype(np.float32)


def _pool_4view_simplex(
    presence_csr: sparse.csr_matrix,
    mol_embeddings: np.ndarray,
    simplex_4: np.ndarray,
    idf: Optional[np.ndarray] = None,
    pca_dim: int = 100,
    pca_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """4-view L2-normalized pooling (4 * d_mol) + unsupervised PCA(pca_dim)."""
    X_bin = presence_csr.astype(np.float64)
    E = np.asarray(mol_embeddings, dtype=np.float64)
    S = np.asarray(simplex_4, dtype=np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64) if idf is not None else None

    blocks = []
    for t in range(4):
        w_t = S[:, t] if idf_64 is None else (idf_64 * S[:, t])
        W_t = X_bin.multiply(w_t).tocsr()
        denom = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U_t = ((W_t @ E) / denom[:, None]).astype(np.float32)
        blocks.append(l2_normalize(U_t))

    U_full = np.concatenate(blocks, axis=1).astype(np.float32)
    U_l2 = l2_normalize(U_full).astype(np.float64)
    eff_d = min(pca_dim, U_l2.shape[0] - 1, U_l2.shape[1])
    pca = PCA(n_components=eff_d, whiten=False, random_state=pca_seed)
    U_pca = pca.fit_transform(U_l2).astype(np.float32)
    return U_full, U_pca


def build_nontaste_4view_controls(
    dataset: FoodDataset,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    save_cache: bool = True,
    cache_dir: Path = PHASE3_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build matched-dimension (3072D + PCA100) non-taste 4-view controls on frozen MoLFormer-XL."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Random Dirichlet(1,1,1,1) 4-view controls (5 seeds: 42..46)
    for s in seeds:
        R = compute_random_4simplex(dataset.n_compounds, seed=s)
        for use_idf, base_var in (
            (False, "MoLFormer_RandomSimplex4View"),
            (True, "MoLFormer_IDFRandomSimplex4View"),
        ):
            var_full = base_var
            var_pca = f"{base_var}_PCA100"
            stem_full = f"MolEncoder__{var_full}__seed{s}"
            stem_pca = f"MolEncoder__{var_pca}__seed{s}"
            if save_cache and (cache_dir / f"{stem_full}.npz").exists() and (cache_dir / f"{stem_pca}.npz").exists():
                Z_f, fids1 = load_phase3_embedding(stem_full, cache_dir=cache_dir)
                Z_p, fids2 = load_phase3_embedding(stem_pca, cache_dir=cache_dir)
                assert fids1 == dataset.food_ids and fids2 == dataset.food_ids
                outputs[("MolEncoder", var_full, s)] = Z_f
                outputs[("MolEncoder", var_pca, s)] = Z_p
                continue

            Z_f, Z_p = _pool_4view_simplex(
                dataset.presence_csr,
                molformer_emb,
                R,
                idf=idf if use_idf else None,
                pca_dim=100,
                pca_seed=42,
            )
            outputs[("MolEncoder", var_full, s)] = Z_f
            outputs[("MolEncoder", var_pca, s)] = Z_p
            if save_cache:
                save_phase3_embedding(stem_full, Z_f, dataset.food_ids, cache_dir=cache_dir)
                save_phase3_embedding(stem_pca, Z_p, dataset.food_ids, cache_dir=cache_dir)
            logger.info("Built MolEncoder::%s (%s) & %s (%s) seed=%d", var_full, Z_f.shape, var_pca, Z_p.shape, s)

    # 2. RDKit PhysChem 4-view controls (deterministic, seed=42)
    Q_physchem = compute_physchem_4simplex(dataset.parent_smiles)
    for use_idf, base_var in (
        (False, "MoLFormer_PhysChem4View"),
        (True, "MoLFormer_IDFPhysChem4View"),
    ):
        var_full = base_var
        var_pca = f"{base_var}_PCA100"
        stem_full = f"MolEncoder__{var_full}__seed42"
        stem_pca = f"MolEncoder__{var_pca}__seed42"
        if save_cache and (cache_dir / f"{stem_full}.npz").exists() and (cache_dir / f"{stem_pca}.npz").exists():
            Z_f, fids1 = load_phase3_embedding(stem_full, cache_dir=cache_dir)
            Z_p, fids2 = load_phase3_embedding(stem_pca, cache_dir=cache_dir)
            assert fids1 == dataset.food_ids and fids2 == dataset.food_ids
            outputs[("MolEncoder", var_full, 42)] = Z_f
            outputs[("MolEncoder", var_pca, 42)] = Z_p
            continue

        Z_f, Z_p = _pool_4view_simplex(
            dataset.presence_csr,
            molformer_emb,
            Q_physchem,
            idf=idf if use_idf else None,
            pca_dim=100,
            pca_seed=42,
        )
        outputs[("MolEncoder", var_full, 42)] = Z_f
        outputs[("MolEncoder", var_pca, 42)] = Z_p
        if save_cache:
            save_phase3_embedding(stem_full, Z_f, dataset.food_ids, cache_dir=cache_dir)
            save_phase3_embedding(stem_pca, Z_p, dataset.food_ids, cache_dir=cache_dir)
        logger.info("Built MolEncoder::%s (%s) & %s (%s)", var_full, Z_f.shape, var_pca, Z_p.shape)

    return outputs
