"""Frozen pre-trained molecular encoders (ChemBERTa-2 primary, MoLFormer-XL secondary).

Extracts single-molecule embeddings for all 55,747 active FooDB compounds once on GPU
(with automatic CPU/MPS fallback), caches them to `results/cache/`, and computes
non-parametric food-level pooling baselines (MeanPool and TasteWeightedPool).
"""

from __future__ import annotations

import argparse
import contextlib
import logging
from typing import Optional

import numpy as np

from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.utils import (
    CACHE_DIR,
    ensure_dirs,
    get_device,
    save_food_embedding,
    set_global_seed,
    setup_logging,
)

logger = logging.getLogger(__name__)

CHEMBERTA_MODEL_ID = "DeepChem/ChemBERTa-77M-MTR"
MOLFORMER_MODEL_ID = "ibm-research/MoLFormer-XL-both-10pct"


def _extract_hf_embeddings(
    smiles_list: list[str],
    model_id: str,
    max_length: int,
    batch_size: int = 64,
    trust_remote_code: bool = False,
    deterministic_eval: bool = False,
    revision: Optional[str] = None,
    use_pooler_if_available: bool = False,
    use_bf16_on_cuda: bool = True,
    device: Optional[str] = None,
) -> np.ndarray:
    """Run length-sorted batched inference with a HuggingFace AutoModel."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    dev = device or get_device(prefer_gpu=True)
    logger.info(
        "Loading %s (revision=%s, trust_remote_code=%s, batch_size=%d) on %s...",
        model_id,
        revision,
        trust_remote_code,
        batch_size,
        dev,
    )

    tok_kwargs: dict = {"trust_remote_code": trust_remote_code}
    mdl_kwargs: dict = {"trust_remote_code": trust_remote_code}
    if revision is not None:
        tok_kwargs["revision"] = revision
        mdl_kwargs["revision"] = revision
    if deterministic_eval:
        mdl_kwargs["deterministic_eval"] = True

    tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
    model = AutoModel.from_pretrained(model_id, **mdl_kwargs)
    model.to(dev)
    model.eval()

    # Sort by SMILES length to minimize padding overhead, then unsort back to exact original order
    n = len(smiles_list)
    order = np.argsort([len(s) for s in smiles_list])
    sorted_smiles = [smiles_list[i] for i in order]

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (dev == "cuda" and use_bf16_on_cuda)
        else contextlib.nullcontext()
    )

    out_chunks: list[np.ndarray] = []
    with torch.inference_mode(), autocast_ctx:
        for start in range(0, n, batch_size):
            batch_smi = sorted_smiles[start : start + batch_size]
            enc = tokenizer(
                batch_smi,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
            outputs = model(**enc)

            if (
                use_pooler_if_available
                and hasattr(outputs, "pooler_output")
                and outputs.pooler_output is not None
            ):
                pooled = outputs.pooler_output
            else:
                last_hidden = outputs.last_hidden_state.float()  # (B, L, D)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

            out_chunks.append(pooled.detach().cpu().float().numpy())
            step = start // batch_size
            if step % 100 == 0 or start + batch_size >= n:
                logger.info(
                    "[%s] Encoded %d / %d compounds",
                    model_id.split("/")[-1],
                    min(start + batch_size, n),
                    n,
                )

    sorted_emb = np.concatenate(out_chunks, axis=0)
    emb = np.empty_like(sorted_emb, dtype=np.float32)
    emb[order] = sorted_emb

    assert np.isfinite(emb).all(), f"Non-finite values in embeddings from {model_id}!"
    del model
    if dev == "cuda":
        torch.cuda.empty_cache()
    return emb


def get_chemberta_embeddings(
    dataset: FoodDataset,
    batch_size: int = 256,
    use_cache: bool = True,
    device: Optional[str] = None,
) -> np.ndarray:
    """Load or extract frozen ChemBERTa-77M-MTR embeddings (V, 384) via attention-masked mean pooling."""
    ensure_dirs()
    cache_path = CACHE_DIR / "mol_embeddings_chemberta.npz"
    if use_cache and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        cached_ids = [str(x) for x in cached["compound_ids"].tolist()]
        if cached_ids == dataset.compound_ids:
            emb = cached["embeddings"].astype(np.float32)
            logger.info("Loaded cached ChemBERTa embeddings: shape=%s", emb.shape)
            return emb

    smiles = dataset.get_canonical_smiles(isomeric=True, use_cache=use_cache)
    emb = _extract_hf_embeddings(
        smiles_list=smiles,
        model_id=CHEMBERTA_MODEL_ID,
        max_length=512,
        batch_size=batch_size,
        trust_remote_code=False,
        deterministic_eval=False,
        revision=None,
        use_pooler_if_available=False,
        device=device,
    )
    assert emb.shape == (dataset.n_compounds, 384), f"Unexpected ChemBERTa shape: {emb.shape}"
    if use_cache:
        np.savez_compressed(
            cache_path,
            embeddings=emb,
            compound_ids=np.asarray(dataset.compound_ids, dtype=object),
        )
        logger.info("Cached ChemBERTa embeddings to %s", cache_path)
    return emb


def get_molformer_embeddings(
    dataset: FoodDataset,
    batch_size: int = 64,
    use_cache: bool = True,
    device: Optional[str] = None,
) -> np.ndarray:
    """Load or extract frozen MoLFormer-XL-both-10pct embeddings (V, 768).

    Canonicalizes SMILES with isomericSmiles=False and passes revision='compat-v4'
    automatically when installed transformers major version < 5.
    """
    import transformers

    ensure_dirs()
    cache_path = CACHE_DIR / "mol_embeddings_molformer.npz"
    if use_cache and cache_path.exists():
        cached = np.load(cache_path, allow_pickle=True)
        cached_ids = [str(x) for x in cached["compound_ids"].tolist()]
        if cached_ids == dataset.compound_ids:
            emb = cached["embeddings"].astype(np.float32)
            logger.info("Loaded cached MoLFormer embeddings: shape=%s", emb.shape)
            return emb

    tf_major = int(transformers.__version__.split(".")[0])
    revision = "compat-v4" if tf_major < 5 else None
    logger.info("Detected transformers==%s (major=%d) -> revision=%s", transformers.__version__, tf_major, revision)

    smiles = dataset.get_canonical_smiles(isomeric=False, use_cache=use_cache)
    emb = _extract_hf_embeddings(
        smiles_list=smiles,
        model_id=MOLFORMER_MODEL_ID,
        max_length=202,
        batch_size=batch_size,
        trust_remote_code=True,
        deterministic_eval=True,
        revision=revision,
        use_pooler_if_available=True,
        use_bf16_on_cuda=True,
        device=device,
    )
    assert emb.shape == (dataset.n_compounds, 768), f"Unexpected MoLFormer shape: {emb.shape}"
    if use_cache:
        np.savez_compressed(
            cache_path,
            embeddings=emb,
            compound_ids=np.asarray(dataset.compound_ids, dtype=object),
        )
        logger.info("Cached MoLFormer embeddings to %s", cache_path)
    return emb


def compute_nonparametric_mol_baselines(
    dataset: FoodDataset,
    mol_emb: np.ndarray,
    backbone_name: str = "ChemBERTa",
    seed: int = 42,
    save_cache: bool = True,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Compute MeanPool and TasteWeightedPool food embeddings from frozen molecule vectors."""
    assert mol_emb.shape[0] == dataset.n_compounds
    counts = np.asarray(dataset.presence_csr.sum(axis=1)).ravel().astype(np.float32)

    mean_pool = (dataset.presence_csr @ mol_emb).astype(np.float32) / np.maximum(
        counts[:, None], 1.0
    )

    views = []
    for t in range(4):
        p_t = dataset.taste_probs[:, t].astype(np.float32)
        num = (dataset.presence_csr @ (mol_emb * p_t[:, None])).astype(np.float32)
        den = (dataset.presence_csr @ p_t).astype(np.float32)
        views.append(num / (den[:, None] + 1e-8))
    tw_pool = np.concatenate(views, axis=1).astype(np.float32)

    results = {
        ("MolEncoder", f"{backbone_name}_MeanPool", seed): mean_pool,
        ("MolEncoder", f"{backbone_name}_TasteWeightedPool", seed): tw_pool,
    }
    if save_cache:
        for (fam, var, s), arr in results.items():
            save_food_embedding(f"{fam}__{var}__seed{s}", arr, dataset.food_ids)
    logger.info(
        "Computed %s non-parametric baselines: MeanPool=%s, TasteWeightedPool=%s",
        backbone_name,
        mean_pool.shape,
        tw_pool.shape,
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frozen molecular embeddings & pooling baselines.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chemberta-batch-size", type=int, default=256)
    parser.add_argument("--molformer-batch-size", type=int, default=64)
    parser.add_argument("--skip-molformer", action="store_true")
    args = parser.parse_args()
    setup_logging()
    set_global_seed(args.seed)

    ds = load_dataset()
    chem_emb = get_chemberta_embeddings(ds, batch_size=args.chemberta_batch_size)
    compute_nonparametric_mol_baselines(ds, chem_emb, backbone_name="ChemBERTa", seed=args.seed)

    if not args.skip_molformer:
        molf_emb = get_molformer_embeddings(ds, batch_size=args.molformer_batch_size)
        compute_nonparametric_mol_baselines(ds, molf_emb, backbone_name="MoLFormer", seed=args.seed)


if __name__ == "__main__":
    main()
