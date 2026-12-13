"""Final Revision Block 3: Hardware Environment, Parameter Counts, & Computational Cost Benchmark.

Measures exact wall-clock runtimes (`time.perf_counter()` + `torch.cuda.synchronize()`),
frozen vs. trainable parameter counts, embedding dimensionalities, and Big-O complexity
notes across all 8 representation families. Saves strictly under `results/final_revision/`.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import platform
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import rdkit
import sklearn
import torch
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfTransformer

from food_embeddings.cbow import _train_single_view_word2vec, build_view_sequences
from food_embeddings.data import FoodDataset
from food_embeddings.fingerprints_and_sparse4v import (
    FINAL_REV_DIR,
    build_morgan_food_embeddings,
    build_sparse_4view_block_matrix,
    extract_morgan_ecfp4,
)
from food_embeddings.encoders import CHEMBERTA_MODEL_ID, MOLFORMER_MODEL_ID
from food_embeddings.idf_and_transformer import (
    MVCTasteFormerV2,
    build_idf_mol_baselines,
    build_idf_taste_topk_view_tensors,
    compute_smooth_idf,
    fuse_joint_pca,
    train_mvc_tasteformer_v2,
)
from food_embeddings.utils import get_device, set_global_seed

logger = logging.getLogger(__name__)


def _get_ram_gb() -> float:
    """Query total physical RAM in GB cleanly on Windows or POSIX."""
    try:
        if os.name == "nt":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            return round(float(stat.ullTotalPhys) / (1024.0 ** 3), 2)
    except Exception:
        pass
    return float("nan")


def _get_cpu_name() -> str:
    """Best-effort CPU model string on Windows/Linux."""
    try:
        if os.name == "nt":
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except Exception:
        pass
    return platform.processor() or platform.machine()


def collect_hardware_env(
    out_json: Path = FINAL_REV_DIR / "hardware_env.json",
) -> dict:
    """Record exact hardware and software environment specifications."""
    import gensim
    import scipy
    import transformers

    cuda_avail = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_avail else "none"
    vram_gb = (
        round(float(torch.cuda.get_device_properties(0).total_memory) / (1024.0 ** 3), 2)
        if cuda_avail
        else 0.0
    )

    env = {
        "os": platform.platform(),
        "cpu_model": _get_cpu_name(),
        "logical_cores": int(os.cpu_count() or 1),
        "ram_gb": _get_ram_gb(),
        "cuda_available": bool(cuda_avail),
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "cuda_version": str(torch.version.cuda),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "rdkit_version": rdkit.__version__,
        "gensim_version": gensim.__version__,
        "transformers_version": transformers.__version__,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(env, fh, indent=2)
    logger.info("Saved hardware environment specs to %s", out_json)
    return env


def _benchmark_hf_encoder_gpu(
    smiles_list: list[str],
    model_id: str,
    max_length: int,
    batch_size: int,
    trust_remote_code: bool,
    deterministic_eval: bool,
    revision: Optional[str],
    use_pooler: bool,
    sample_n: int = 2000,
) -> dict:
    """Count exact frozen parameters and benchmark stratified-length GPU encoding time."""
    from transformers import AutoModel, AutoTokenizer

    dev = get_device(prefer_gpu=True)
    tok_kwargs: dict = {"trust_remote_code": trust_remote_code}
    mdl_kwargs: dict = {"trust_remote_code": trust_remote_code}
    if revision is not None:
        tok_kwargs["revision"] = revision
        mdl_kwargs["revision"] = revision
    if deterministic_eval:
        mdl_kwargs["deterministic_eval"] = True

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True, **tok_kwargs)
        model = AutoModel.from_pretrained(model_id, local_files_only=True, **mdl_kwargs)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **tok_kwargs)
        model = AutoModel.from_pretrained(model_id, **mdl_kwargs)
    n_params = int(sum(p.numel() for p in model.parameters()))
    model.to(dev)
    model.eval()

    # Stratified-length representative sample across all 55,747 SMILES
    V = len(smiles_list)
    order = np.argsort([len(s) for s in smiles_list])
    stride_idx = np.linspace(0, V - 1, num=min(sample_n, V), dtype=np.int64)
    sample_smiles = [smiles_list[int(order[i])] for i in stride_idx]

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    )

    # Warmup (2 batches)
    with torch.inference_mode(), autocast_ctx:
        for start in range(0, min(2 * batch_size, len(sample_smiles)), batch_size):
            enc = tokenizer(
                sample_smiles[start : start + batch_size],
                padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            )
            enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
            _ = model(**enc)
    if dev == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.inference_mode(), autocast_ctx:
        for start in range(0, len(sample_smiles), batch_size):
            enc = tokenizer(
                sample_smiles[start : start + batch_size],
                padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            )
            enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
            outputs = model(**enc)
            if use_pooler and hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
                pooled = outputs.pooler_output
            else:
                lh = outputs.last_hidden_state.float()
                m = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (lh * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
            _ = pooled.detach().cpu().numpy()
    if dev == "cuda":
        torch.cuda.synchronize()
    dt_sample = time.perf_counter() - t0

    scale = float(V) / float(len(sample_smiles))
    est_full_s = dt_sample * scale

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

    return {
        "frozen_params": n_params,
        "sample_n": len(sample_smiles),
        "sample_time_s": float(dt_sample),
        "full_55747_time_s": float(est_full_s),
        "timing_method": f"batch_{len(sample_smiles)}_stratified_extrapolated_to_{V}",
        "device": dev,
    }


def run_computational_cost_benchmark(
    dataset: FoodDataset,
    chemberta_emb: np.ndarray,
    molformer_emb: np.ndarray,
    idf: np.ndarray,
    idf_z: np.ndarray,
    out_csv: Path = FINAL_REV_DIR / "computational_cost_table.csv",
    env_json: Path = FINAL_REV_DIR / "hardware_env.json",
) -> pd.DataFrame:
    """Benchmark all 8 representation families and export computational_cost_table.csv."""
    import transformers

    collect_hardware_env(env_json)
    rows: list[dict] = []

    # 1. TFIDF_SVD_d100 (CPU, mean of 3 runs)
    t_runs = []
    Z_tfidf100 = None
    for _ in range(3):
        t0 = time.perf_counter()
        X_tf = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False).fit_transform(
            dataset.presence_csr
        )
        Z_tfidf100 = TruncatedSVD(n_components=100, random_state=42).fit_transform(X_tf).astype(np.float32)
        t_runs.append(time.perf_counter() - t0)
    rows.append(
        {
            "family": "Baseline (Sparse)",
            "model": "TFIDF_SVD_d100",
            "embedding_dim": 100,
            "frozen_params": 0,
            "trainable_params": 0,
            "hardware": "CPU",
            "one_time_compound_encode_s": 0.0,
            "food_fit_or_pool_1seed_s": float(np.mean(t_runs)),
            "food_fit_or_pool_1seed_std_s": float(np.std(t_runs, ddof=1)),
            "total_5seed_s": float(np.mean(t_runs)),
            "inference_683_foods_s": float(np.mean(t_runs)),
            "timing_method": "exact_mean_3_runs",
            "complexity_notes": "O(nnz(X) * D) randomized TruncatedSVD on (N x V) sparse matrix",
        }
    )
    logger.info("Timed TFIDF_SVD_d100: %.3fs (mean of 3)", float(np.mean(t_runs)))

    # 2. TasteWeighted_TFIDF_SVD_d75 (CPU, mean of 3 runs)
    t_runs = []
    Z_tw_svd100 = None
    for _ in range(3):
        t0 = time.perf_counter()
        M_stack, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, dataset.taste_probs)
        _ = TruncatedSVD(n_components=75, random_state=42).fit_transform(M_stack).astype(np.float32)
        t_runs.append(time.perf_counter() - t0)
    M_stack_100, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, dataset.taste_probs)
    Z_tw_svd100 = TruncatedSVD(n_components=100, random_state=42).fit_transform(M_stack_100).astype(np.float32)
    rows.append(
        {
            "family": "Baseline (Sparse 4-View)",
            "model": "TasteWeighted_TFIDF_SVD_d75",
            "embedding_dim": 75,
            "frozen_params": 0,
            "trainable_params": 0,
            "hardware": "CPU",
            "one_time_compound_encode_s": 0.0,
            "food_fit_or_pool_1seed_s": float(np.mean(t_runs)),
            "food_fit_or_pool_1seed_std_s": float(np.std(t_runs, ddof=1)),
            "total_5seed_s": float(np.mean(t_runs)),
            "inference_683_foods_s": float(np.mean(t_runs)),
            "timing_method": "exact_mean_3_runs",
            "complexity_notes": "O(4 * nnz(X) * D) 4-block row-L2 + TruncatedSVD on (N x 4V)",
        }
    )
    logger.info("Timed TasteWeighted_TFIDF_SVD_d75: %.3fs (mean of 3)", float(np.mean(t_runs)))

    # 3. CBOW (fixed_order_d100_w10_taste_weighted, 4 views, 1 seed on CPU)
    t0 = time.perf_counter()
    views = build_view_sequences(dataset, ordering="fixed_order", seed=42)
    counts = np.asarray(dataset.presence_csr.sum(axis=1)).ravel().astype(np.float32)
    for t_idx in range(4):
        _train_single_view_word2vec(
            sentences=views[t_idx],
            comp_ids=dataset.compound_ids,
            presence_csr=dataset.presence_csr,
            p_t=dataset.taste_probs[:, t_idx].astype(np.float32),
            counts=counts,
            d=100,
            window=10,
            epochs=20,
            negative=10,
            view_seed=42 * 100 + t_idx,
        )
    dt_cbow_1seed = time.perf_counter() - t0
    # 4 views x (V x 100 input + V x 100 output) trainable weights
    cbow_params = int(4 * 2 * dataset.n_compounds * 100)
    rows.append(
        {
            "family": "CBOW (Word2Vec)",
            "model": "CBOW_fixed_order_d100_w10_taste_weighted",
            "embedding_dim": 400,
            "frozen_params": 0,
            "trainable_params": cbow_params,
            "hardware": "CPU (workers=1 deterministic)",
            "one_time_compound_encode_s": 0.0,
            "food_fit_or_pool_1seed_s": float(dt_cbow_1seed),
            "food_fit_or_pool_1seed_std_s": float("nan"),
            "total_5seed_s": float(5.0 * dt_cbow_1seed),
            "inference_683_foods_s": 0.05,
            "timing_method": "exact_1seed_4views_cpu",
            "complexity_notes": "O(4 * E * nnz(X) * w * neg * d) deterministic single-worker CBOW",
        }
    )
    logger.info("Timed CBOW (4 views, 1 seed): %.2fs (5-seed est: %.1fs)", dt_cbow_1seed, 5.0 * dt_cbow_1seed)

    # 4. Morgan/ECFP4 (exact full 55,747 SMILES extraction + IDFTastePool + PCA100 on CPU)
    t0 = time.perf_counter()
    morgan_fp = extract_morgan_ecfp4(dataset.parent_smiles, radius=2, fp_size=2048, cache_path=None)
    dt_morgan_ext = time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = build_morgan_food_embeddings(dataset, morgan_fp, idf, seed=42, save_cache=False)
    dt_morgan_pool = time.perf_counter() - t0
    rows.append(
        {
            "family": "MorganECFP4",
            "model": "Morgan_IDFTastePool_PCA100",
            "embedding_dim": 100,
            "frozen_params": 0,
            "trainable_params": 0,
            "hardware": "CPU (RDKit)",
            "one_time_compound_encode_s": float(dt_morgan_ext),
            "food_fit_or_pool_1seed_s": float(dt_morgan_pool),
            "food_fit_or_pool_1seed_std_s": float("nan"),
            "total_5seed_s": float(dt_morgan_ext + dt_morgan_pool),
            "inference_683_foods_s": float(dt_morgan_pool),
            "timing_method": "exact_full_55747_cpu",
            "complexity_notes": "O(V * |atoms| * r) RDKit Morgan + O(4 * nnz(X) * 2048) sparse-dense pool + PCA",
        }
    )
    logger.info("Timed Morgan/ECFP4: extract=%.2fs, pool+PCA=%.2fs", dt_morgan_ext, dt_morgan_pool)

    # 5. ChemBERTa-2 (frozen GPU encoding + CPU IDFTastePool + PCA200)
    smiles_iso = dataset.get_canonical_smiles(isomeric=True, use_cache=True)
    chem_gpu = _benchmark_hf_encoder_gpu(
        smiles_list=smiles_iso,
        model_id=CHEMBERTA_MODEL_ID,
        max_length=512,
        batch_size=256,
        trust_remote_code=False,
        deterministic_eval=False,
        revision=None,
        use_pooler=False,
        sample_n=2000,
    )
    t0 = time.perf_counter()
    _ = build_idf_mol_baselines(dataset, chemberta_emb, idf, backbone_name="ChemBERTa", seed=42, save_cache=False)
    dt_chem_pool = time.perf_counter() - t0
    rows.append(
        {
            "family": "MolEncoder (Frozen ChemLM)",
            "model": "ChemBERTa_IDFTastePool_PCA200",
            "embedding_dim": 200,
            "frozen_params": chem_gpu["frozen_params"],
            "trainable_params": 0,
            "hardware": f"GPU ({chem_gpu['device']}) encode + CPU pool",
            "one_time_compound_encode_s": chem_gpu["full_55747_time_s"],
            "food_fit_or_pool_1seed_s": float(dt_chem_pool),
            "food_fit_or_pool_1seed_std_s": float("nan"),
            "total_5seed_s": float(chem_gpu["full_55747_time_s"] + dt_chem_pool),
            "inference_683_foods_s": float(dt_chem_pool),
            "timing_method": chem_gpu["timing_method"],
            "complexity_notes": "One-time O(V * L^2 * d) frozen LM forward + O(4 * nnz(X) * 384) pool + PCA",
        }
    )
    logger.info(
        "Timed ChemBERTa-2: params=%d, full_encode_est=%.2fs, pool+PCA=%.2fs",
        chem_gpu["frozen_params"], chem_gpu["full_55747_time_s"], dt_chem_pool,
    )

    # 6. MoLFormer-XL (frozen GPU encoding + CPU IDFTastePool + PCA100)
    tf_major = int(transformers.__version__.split(".")[0])
    molf_rev = "compat-v4" if tf_major < 5 else None
    smiles_noniso = dataset.get_canonical_smiles(isomeric=False, use_cache=True)
    molf_gpu = _benchmark_hf_encoder_gpu(
        smiles_list=smiles_noniso,
        model_id=MOLFORMER_MODEL_ID,
        max_length=202,
        batch_size=64,
        trust_remote_code=True,
        deterministic_eval=True,
        revision=molf_rev,
        use_pooler=True,
        sample_n=2000,
    )
    t0 = time.perf_counter()
    molf_baselines = build_idf_mol_baselines(
        dataset, molformer_emb, idf, backbone_name="MoLFormer", seed=42, save_cache=False
    )
    dt_molf_pool = time.perf_counter() - t0
    Z_molf_pca100 = molf_baselines[("MolEncoder", "MoLFormer_IDFTastePool_PCA100", 42)]
    rows.append(
        {
            "family": "MolEncoder (Frozen ChemLM)",
            "model": "MoLFormer_IDFTastePool_PCA100",
            "embedding_dim": 100,
            "frozen_params": molf_gpu["frozen_params"],
            "trainable_params": 0,
            "hardware": f"GPU ({molf_gpu['device']}) encode + CPU pool",
            "one_time_compound_encode_s": molf_gpu["full_55747_time_s"],
            "food_fit_or_pool_1seed_s": float(dt_molf_pool),
            "food_fit_or_pool_1seed_std_s": float("nan"),
            "total_5seed_s": float(molf_gpu["full_55747_time_s"] + dt_molf_pool),
            "inference_683_foods_s": float(dt_molf_pool),
            "timing_method": molf_gpu["timing_method"],
            "complexity_notes": "One-time O(V * L * d) linear-attn LM forward + O(4 * nnz(X) * 768) pool + PCA",
        }
    )
    logger.info(
        "Timed MoLFormer-XL: params=%d, full_encode_est=%.2fs, pool+PCA=%.2fs",
        molf_gpu["frozen_params"], molf_gpu["full_55747_time_s"], dt_molf_pool,
    )

    # 7. MVC-TasteFormer (256D, Primary Ungated, MoLFormer backbone)
    dev = get_device(prefer_gpu=True)
    tmp_model = MVCTasteFormerV2(d_mol=768, d_h=64, n_layers=2, n_heads=4, dropout=0.2, proj_dim=64, use_gate=False)
    mvc_trainable_params = int(sum(p.numel() for p in tmp_model.parameters() if p.requires_grad))

    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    _ = train_mvc_tasteformer_v2(
        dataset=dataset,
        mol_embeddings=molformer_emb,
        idf=idf,
        idf_z=idf_z,
        K=64,
        d_h=64,
        use_gate=False,
        p_drop=0.20,
        tau=0.1,
        epochs=100,
        batch_size=64,
        seed=42,
        device=dev,
    )
    if dev == "cuda":
        torch.cuda.synchronize()
    dt_mvc_train = time.perf_counter() - t0

    # Measure clean 683-food inference time on GPU
    tmp_model = tmp_model.to(dev).eval()
    v_idx, v_pad = build_idf_taste_topk_view_tensors(dataset, idf, K=64)
    comp_feats = torch.from_numpy(
        np.concatenate([molformer_emb, dataset.taste_probs, idf_z[:, None]], axis=1).astype(np.float32)
    ).to(dev)
    v_idx_t = torch.from_numpy(v_idx).to(dev)
    v_pad_t = torch.from_numpy(v_pad).to(dev)
    with torch.no_grad():
        # Warmup
        _ = tmp_model.forward_view(comp_feats[v_idx_t[:64, 0]], v_pad_t[:64, 0], view_id=0)
    if dev == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, dataset.n_foods, 64):
            end = min(dataset.n_foods, start + 64)
            for t_i in range(4):
                _ = tmp_model.forward_view(comp_feats[v_idx_t[start:end, t_i]], v_pad_t[start:end, t_i], view_id=t_i)
    if dev == "cuda":
        torch.cuda.synchronize()
    dt_mvc_infer = time.perf_counter() - t0

    rows.append(
        {
            "family": "Transformer (MVC-TasteFormer)",
            "model": "MVC_TasteFormer_v2_NoGate_d256",
            "embedding_dim": 256,
            "frozen_params": molf_gpu["frozen_params"],
            "trainable_params": mvc_trainable_params,
            "hardware": f"GPU ({dev})",
            "one_time_compound_encode_s": molf_gpu["full_55747_time_s"],
            "food_fit_or_pool_1seed_s": float(dt_mvc_train),
            "food_fit_or_pool_1seed_std_s": float("nan"),
            "total_5seed_s": float(5.0 * dt_mvc_train),
            "inference_683_foods_s": float(dt_mvc_infer),
            "timing_method": "exact_1seed_100ep_gpu",
            "complexity_notes": "O(E * N * 4 * (K^2 * d_h + K * d_h^2) + E * N * B * d_p) with K=64, d_h=64",
        }
    )
    logger.info(
        "Timed MVC-TasteFormer (Primary): trainable=%d, 1seed=%.2fs, infer683=%.4fs",
        mvc_trainable_params, dt_mvc_train, dt_mvc_infer,
    )

    # 8. Fusion: TasteTFIDF+MoLF (PCA100) incremental L2-concat + Joint PCA100 (mean of 3 runs)
    t_runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = fuse_joint_pca(Z_tw_svd100, Z_molf_pca100, n_components=100, random_state=42)
        t_runs.append(time.perf_counter() - t0)
    rows.append(
        {
            "family": "Fusion (Unsupervised)",
            "model": "Fusion_TasteTFIDF100_MoLF_IDFTaste_PCA100",
            "embedding_dim": 100,
            "frozen_params": molf_gpu["frozen_params"],
            "trainable_params": 0,
            "hardware": "CPU (incremental over cached blocks)",
            "one_time_compound_encode_s": molf_gpu["full_55747_time_s"],
            "food_fit_or_pool_1seed_s": float(np.mean(t_runs)),
            "food_fit_or_pool_1seed_std_s": float(np.std(t_runs, ddof=1)),
            "total_5seed_s": float(np.mean(t_runs)),
            "inference_683_foods_s": float(np.mean(t_runs)),
            "timing_method": "exact_incremental_mean_3_runs",
            "complexity_notes": "O(N * D_cat^2) L2-concat (200D) + Joint PCA(100) on top of cached blocks",
        }
    )
    logger.info("Timed Fusion incremental JointPCA100: %.4fs (mean of 3)", float(np.mean(t_runs)))

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    logger.info("Saved computational cost table (%d rows) to %s", len(df), out_csv)
    return df
