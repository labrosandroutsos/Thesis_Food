"""Option A Block 4: 50-Subsample Clustering Stability, Exact Full-55,747 GPU Runtime,
and VirtuousMultiTaste Prediction Confidence Audit.

Strictly isolated under `results/option_a/`. Reads prior cached embeddings strictly read-only.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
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
from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedShuffleSplit

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import hungarian_macro_metrics
from food_embeddings.fingerprints_and_sparse4v import FINAL_REV_EMBEDDINGS_DIR
from food_embeddings.encoders import CHEMBERTA_MODEL_ID, MOLFORMER_MODEL_ID
from food_embeddings.nmf_rdkit_graph import (
    OPT_A_CACHE_DIR,
    OPT_A_DIR,
    OPT_A_EMBEDDINGS_DIR,
    build_rdkit2d_food_embeddings,
)
from food_embeddings.ablations_and_controls import (
    PHASE2_5_EMBEDDINGS_DIR,
    PHASE2_EMBEDDINGS_DIR,
    PHASE3_EMBEDDINGS_DIR,
    load_phase3_embedding,
)
from food_embeddings.utils import DEFAULT_SEEDS, REPO_ROOT, TASTE_NAMES, get_device, l2_normalize

logger = logging.getLogger(__name__)

# All 11 key models specified in Section 6.1
STABILITY_11_MODELS: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("Baseline", "TFIDF_SVD_d100", (42,)),
    ("Baseline", "Random4V_TFIDF_SVD_d75", DEFAULT_SEEDS),
    ("Baseline", "PhysChem4V_TFIDF_SVD_d100", (42,)),
    ("Baseline", "TasteWeighted_TFIDF_SVD_d75", (42,)),
    ("Baseline", "TFIDF_NMF_d100", (42,)),
    ("MorganECFP4", "Morgan_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "ChemBERTa_IDFTastePool_PCA200", (42,)),
    ("MolEncoder", "MoLFormer_IDFTastePool_PCA100", (42,)),
    ("MolEncoder", "MoLFormer_RandomSimplex4View_PCA100", DEFAULT_SEEDS),
    ("Transformer", "MVC_TasteFormer_v2_NoGate_d256", DEFAULT_SEEDS),
    ("Fusion", "TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", (42,)),
)

STABILITY_PAIRED_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::Random4V_TFIDF_SVD_d75"),
    ("Baseline::TasteWeighted_TFIDF_SVD_d75", "Baseline::TFIDF_SVD_d100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "Baseline::TFIDF_SVD_d100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "MorganECFP4::Morgan_IDFTastePool_PCA100"),
    ("Fusion::TasteTFIDF100_MoLFormerIDFTastePCA100_JointPCA100", "MolEncoder::MoLFormer_RandomSimplex4View_PCA100"),
    ("MolEncoder::MoLFormer_IDFTastePool_PCA100", "MorganECFP4::Morgan_IDFTastePool_PCA100"),
)


def load_embedding_any_stage(stem: str) -> tuple[np.ndarray, list[str]]:
    for d in (
        OPT_A_EMBEDDINGS_DIR,
        FINAL_REV_EMBEDDINGS_DIR,
        PHASE3_EMBEDDINGS_DIR,
        PHASE2_5_EMBEDDINGS_DIR,
        PHASE2_EMBEDDINGS_DIR,
    ):
        if (d / f"{stem}.npz").exists():
            return load_phase3_embedding(stem, cache_dir=d)
    raise FileNotFoundError(f"Embedding cache not found across all phases for {stem}")


# ---------------------------------------------------------------------------
# Section 6.1: 50 Stratified 85% Subsample Clustering Stability
# ---------------------------------------------------------------------------


def draw_stratified_subsamples(
    y_true: np.ndarray,
    n_subsamples: int = 50,
    frac: float = 0.85,
) -> list[np.ndarray]:
    """Draw B deterministic stratified 85% food subsamples (seeds 0..B-1) preserving all 30 classes (>=2 each)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    N = len(y_true)
    n_sub = int(round(frac * N))
    n_classes = len(np.unique(y_true))

    subsamples: list[np.ndarray] = []
    for b in range(n_subsamples):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n_sub, random_state=b)
        sub_idx, _ = next(sss.split(np.zeros(N), y_true))
        sub_idx = np.sort(sub_idx)
        uniq, cnts = np.unique(y_true[sub_idx], return_counts=True)
        assert len(uniq) == n_classes, f"Subsample {b} lost classes: {len(uniq)} != {n_classes}"
        assert int(cnts.min()) >= 2, f"Subsample {b} has class with <2 samples: min={cnts.min()}"
        subsamples.append(sub_idx)
    return subsamples


def _subsample_model_worker(
    fam: str,
    var: str,
    seeds: tuple[int, ...],
    subsamples: list[np.ndarray],
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
) -> tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Re-run Spectral Cosine (k=30) from scratch on all B 580x580 subsamples for one model."""
    key = f"{fam}::{var}"
    B = len(subsamples)
    ami_b = np.zeros(B, dtype=np.float64)
    ari_b = np.zeros(B, dtype=np.float64)
    mf1_b = np.zeros(B, dtype=np.float64)
    kact_b = np.zeros(B, dtype=np.float64)

    S_list = []
    for s in seeds:
        emb, fids = load_embedding_any_stage(f"{fam}__{var}__seed{s}")
        assert fids == expected_food_ids
        X_l2 = l2_normalize(emb).astype(np.float64)
        S = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0)
        np.fill_diagonal(S, 1.0)
        S_list.append(S)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for b, idx in enumerate(subsamples):
            yt = y_true[idx]
            a_vals, r_vals, f_vals, k_vals = [], [], [], []
            for S in S_list:
                S_sub = S[np.ix_(idx, idx)]
                yp = SpectralClustering(
                    n_clusters=30, affinity="precomputed", assign_labels="kmeans", random_state=42
                ).fit_predict(S_sub)
                a_vals.append(float(adjusted_mutual_info_score(yt, yp, average_method="arithmetic")))
                r_vals.append(float(adjusted_rand_score(yt, yp)))
                f_vals.append(float(hungarian_macro_metrics(yt, yp, n_true_classes=n_classes)[0]))
                k_vals.append(float(len(np.unique(yp[yp >= 0]))))
            ami_b[b] = float(np.mean(a_vals))
            ari_b[b] = float(np.mean(r_vals))
            mf1_b[b] = float(np.mean(f_vals))
            kact_b[b] = float(np.mean(k_vals))

    return key, ami_b, ari_b, mf1_b, kact_b


def run_subsampling_clustering_stability(
    dataset: FoodDataset,
    model_specs: tuple[tuple[str, str, tuple[int, ...]], ...] = STABILITY_11_MODELS,
    paired_specs: tuple[tuple[str, str], ...] = STABILITY_PAIRED_COMPARISONS,
    n_subsamples: int = 50,
    frac: float = 0.85,
    n_workers: int = 11,
    out_summary_csv: Path = OPT_A_DIR / "subsampling_clustering_stability.csv",
    out_paired_csv: Path = OPT_A_DIR / "subsampling_paired_diffs.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run B=50 stratified 85% food subsamples re-fitting Spectral Cosine k=30 from scratch."""
    subsamples = draw_stratified_subsamples(dataset.y_true, n_subsamples=n_subsamples, frac=frac)
    logger.info("Running %d-subsample (85%% = %d foods) Spectral Cosine stability across %d models...", n_subsamples, len(subsamples[0]), len(model_specs))

    stores: dict[str, dict[str, np.ndarray]] = {}
    sum_rows: list[dict] = []

    with ProcessPoolExecutor(max_workers=min(max(1, n_workers), len(model_specs))) as ex:
        futs = [
            ex.submit(
                _subsample_model_worker, fam, var, seeds, subsamples,
                dataset.food_ids, dataset.y_true, dataset.n_classes,
            )
            for fam, var, seeds in model_specs
        ]
        for fut in as_completed(futs):
            key, ami_b, ari_b, mf1_b, kact_b = fut.result()
            stores[key] = {"ami": ami_b, "ari": ari_b, "mf1": mf1_b}
            sum_rows.append(
                {
                    "model_key": key,
                    "n_subsamples": int(n_subsamples),
                    "n_foods_per_subsample": int(len(subsamples[0])),
                    "k_actual_mean": float(kact_b.mean()),
                    "ami_mean": float(ami_b.mean()),
                    "ami_std": float(ami_b.std(ddof=1)),
                    "ami_p025": float(np.percentile(ami_b, 2.5)),
                    "ami_p975": float(np.percentile(ami_b, 97.5)),
                    "ari_mean": float(ari_b.mean()),
                    "ari_std": float(ari_b.std(ddof=1)),
                    "ari_p025": float(np.percentile(ari_b, 2.5)),
                    "ari_p975": float(np.percentile(ari_b, 97.5)),
                    "mapped_macro_f1_mean": float(mf1_b.mean()),
                    "mapped_macro_f1_std": float(mf1_b.std(ddof=1)),
                    "mapped_macro_f1_p025": float(np.percentile(mf1_b, 2.5)),
                    "mapped_macro_f1_p975": float(np.percentile(mf1_b, 97.5)),
                }
            )
            logger.info(
                "Stability [%s]: AMI=%.4f +- %.4f [%.4f, %.4f] | MapF1=%.4f",
                key, ami_b.mean(), ami_b.std(ddof=1), np.percentile(ami_b, 2.5), np.percentile(ami_b, 97.5), mf1_b.mean(),
            )

    df_sum = pd.DataFrame(sum_rows).sort_values("ami_mean", ascending=False).reset_index(drop=True)
    out_summary_csv.parent.mkdir(parents=True, exist_ok=True)
    df_sum.to_csv(out_summary_csv, index=False)

    paired_rows: list[dict] = []
    for m_a, m_b in paired_specs:
        for metric_label, m_key in (("AMI_k30", "ami"), ("Mapped_Macro_F1_k30", "mf1"), ("ARI_k30", "ari")):
            va = stores[m_a][m_key]
            vb = stores[m_b][m_key]
            diff = va - vb
            p025 = float(np.percentile(diff, 2.5))
            p975 = float(np.percentile(diff, 97.5))
            paired_rows.append(
                {
                    "metric": metric_label,
                    "model_A": m_a,
                    "model_B": m_b,
                    "mean_A": float(va.mean()),
                    "mean_B": float(vb.mean()),
                    "diff_mean_A_minus_B": float(diff.mean()),
                    "diff_std": float(diff.std(ddof=1)),
                    "diff_p025": p025,
                    "diff_p975": p975,
                    "prop_A_gt_B": float((diff > 0.0).mean()),
                    "n_A_gt_B": int((diff > 0.0).sum()),
                    "n_subsamples": int(n_subsamples),
                    "interval_excludes_zero": bool((p025 > 0.0) or (p975 < 0.0)),
                }
            )

    df_paired = pd.DataFrame(paired_rows)
    df_paired.to_csv(out_paired_csv, index=False)
    logger.info("Saved 50-subsample stability (%d models) & paired diffs (%d rows).", len(df_sum), len(df_paired))
    return df_sum, df_paired


# ---------------------------------------------------------------------------
# Section 6.2: Exact Full-55,747 GPU Runtime & VirtuousMultiTaste Audit
# ---------------------------------------------------------------------------


def _exact_full_hf_gpu_timing(
    smiles_list: list[str],
    model_id: str,
    max_length: int,
    batch_size: int,
    trust_remote_code: bool,
    deterministic_eval: bool,
    revision: Optional[str],
    use_pooler: bool,
) -> dict:
    """Measure EXACT (non-extrapolated) GPU forward pass wall-clock time across all 55,747 SMILES."""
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

    n = len(smiles_list)
    order = np.argsort([len(s) for s in smiles_list])
    sorted_smiles = [smiles_list[i] for i in order]

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else contextlib.nullcontext()
    )

    # Warmup (2 batches)
    with torch.inference_mode(), autocast_ctx:
        for start in range(0, min(2 * batch_size, n), batch_size):
            enc = tokenizer(
                sorted_smiles[start : start + batch_size],
                padding=True, truncation=True, max_length=max_length, return_tensors="pt",
            )
            enc = {k: v.to(dev, non_blocking=True) for k, v in enc.items()}
            _ = model(**enc)
    if dev == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.inference_mode(), autocast_ctx:
        for start in range(0, n, batch_size):
            enc = tokenizer(
                sorted_smiles[start : start + batch_size],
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
    dt_full = time.perf_counter() - t0

    del model
    if dev == "cuda":
        torch.cuda.empty_cache()

    return {
        "n_compounds": n,
        "frozen_params": n_params,
        "exact_full_55747_gpu_s": float(dt_full),
        "compounds_per_sec": float(n / dt_full),
        "device": dev,
    }


def run_exact_runtime_and_virtuous_audit(
    dataset: FoodDataset,
    idf: np.ndarray,
    rdkit2d: np.ndarray,
    rdkit2d_meta: dict,
    out_runtime_csv: Path = OPT_A_DIR / "exact_runtime_opt_a.csv",
    out_virtuous_csv: Path = OPT_A_DIR / "virtuous_confidence_audit.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure exact full-55,747 GPU timings + Option A baseline timings + VirtuousMultiTaste confidence audit."""
    import transformers

    rows: list[dict] = []

    # 1. Exact full-55,747 ChemBERTa-2 GPU timing
    smiles_iso = dataset.get_canonical_smiles(isomeric=True, use_cache=True)
    chem_t = _exact_full_hf_gpu_timing(
        smiles_iso, CHEMBERTA_MODEL_ID, max_length=512, batch_size=256,
        trust_remote_code=False, deterministic_eval=False, revision=None, use_pooler=False,
    )
    rows.append(
        {
            "component": "ChemBERTa-2 (exact full 55,747 SMILES)",
            "hardware": f"GPU ({chem_t['device']})",
            "frozen_params": chem_t["frozen_params"],
            "n_compounds": chem_t["n_compounds"],
            "wall_clock_s": chem_t["exact_full_55747_gpu_s"],
            "throughput_per_s": chem_t["compounds_per_sec"],
            "timing_method": "exact_full_55747_gpu_bf16",
        }
    )
    logger.info("EXACT full-55,747 ChemBERTa-2 GPU time: %.2fs (%.1f mol/s)", chem_t["exact_full_55747_gpu_s"], chem_t["compounds_per_sec"])

    # 2. Exact full-55,747 MoLFormer-XL GPU timing
    tf_major = int(transformers.__version__.split(".")[0])
    molf_rev = "compat-v4" if tf_major < 5 else None
    smiles_noniso = dataset.get_canonical_smiles(isomeric=False, use_cache=True)
    molf_t = _exact_full_hf_gpu_timing(
        smiles_noniso, MOLFORMER_MODEL_ID, max_length=202, batch_size=64,
        trust_remote_code=True, deterministic_eval=True, revision=molf_rev, use_pooler=True,
    )
    rows.append(
        {
            "component": "MoLFormer-XL (exact full 55,747 SMILES)",
            "hardware": f"GPU ({molf_t['device']})",
            "frozen_params": molf_t["frozen_params"],
            "n_compounds": molf_t["n_compounds"],
            "wall_clock_s": molf_t["exact_full_55747_gpu_s"],
            "throughput_per_s": molf_t["compounds_per_sec"],
            "timing_method": "exact_full_55747_gpu_bf16",
        }
    )
    logger.info("EXACT full-55,747 MoLFormer-XL GPU time: %.2fs (%.1f mol/s)", molf_t["exact_full_55747_gpu_s"], molf_t["compounds_per_sec"])

    # 3. RDKit2D extraction (from exact meta) + CPU pooling timing
    rows.append(
        {
            "component": f"RDKit2D extraction ({rdkit2d_meta['n_kept_desc']} descriptors, 55,747 SMILES)",
            "hardware": f"CPU ({rdkit2d_meta['extract_workers']} workers)",
            "frozen_params": 0,
            "n_compounds": dataset.n_compounds,
            "wall_clock_s": float(rdkit2d_meta["extract_time_s"]),
            "throughput_per_s": float(dataset.n_compounds / max(rdkit2d_meta["extract_time_s"], 1e-6)),
            "timing_method": "exact_full_55747_cpu",
        }
    )
    t0 = time.perf_counter()
    _ = build_rdkit2d_food_embeddings(dataset, rdkit2d, idf, seed=42, save_cache=False)
    dt_rd_pool = time.perf_counter() - t0
    rows.append(
        {
            "component": "RDKit2D 4-variant food pooling + PCA100",
            "hardware": "CPU",
            "frozen_params": 0,
            "n_compounds": dataset.n_compounds,
            "wall_clock_s": float(dt_rd_pool),
            "throughput_per_s": float(dataset.n_foods / max(dt_rd_pool, 1e-6)),
            "timing_method": "exact_683_foods_cpu",
        }
    )

    # 4. Cached exact fit timings recorded during Option A Block 1 builds (NMF + BipartiteGraph)
    for label, stem, hw in (
        ("TFIDF_NMF_d75", "Baseline__TFIDF_NMF_d75__seed42", "CPU"),
        ("TFIDF_NMF_d100", "Baseline__TFIDF_NMF_d100__seed42", "CPU"),
        ("Taste_TFIDF_NMF_d75", "Baseline__Taste_TFIDF_NMF_d75__seed42", "CPU"),
        ("Taste_TFIDF_NMF_d100", "Baseline__Taste_TFIDF_NMF_d100__seed42", "CPU"),
        ("NormBiAdj_SVD_d100", "BipartiteGraph__NormBiAdj_SVD_d100__seed42", "CPU"),
        ("LightGCN_2Hop_d100", "BipartiteGraph__LightGCN_2Hop_d100__seed42", "CPU"),
        ("BipartiteGAE_d128 (1 seed, 60 epochs)", "BipartiteGraph__BipartiteGAE_d128__seed42", "GPU (cuda)"),
    ):
        p = OPT_A_EMBEDDINGS_DIR / f"{stem}.npz"
        if p.exists():
            d = np.load(p, allow_pickle=True)
            dt = float(d["meta_fit_time_s"]) if "meta_fit_time_s" in d else float("nan")
            rows.append(
                {
                    "component": label,
                    "hardware": hw,
                    "frozen_params": 0,
                    "n_compounds": dataset.n_compounds,
                    "wall_clock_s": dt,
                    "throughput_per_s": float(dataset.n_foods / dt) if (np.isfinite(dt) and dt > 0) else float("nan"),
                    "timing_method": "exact_fit_wall_clock",
                }
            )

    df_rt = pd.DataFrame(rows)
    out_runtime_csv.parent.mkdir(parents=True, exist_ok=True)
    df_rt.to_csv(out_runtime_csv, index=False)
    logger.info("Saved exact Option A runtime table (%d rows) to %s", len(df_rt), out_runtime_csv)

    # 5. VirtuousMultiTaste Prediction Confidence & Applicability-Domain Proxy Audit
    # Check if VirtuousMultiTaste source/model/training SMILES exist anywhere in the repo
    virt_matches = [
        str(p.relative_to(REPO_ROOT))
        for p in REPO_ROOT.rglob("*")
        if p.is_file()
        and ".git" not in p.parts
        and ".venv" not in p.parts
        and "virtuous" in p.name.lower()
    ]
    source_status = ",".join(virt_matches) if virt_matches else "virtuous_source_not_in_repo"

    tp = dataset.taste_probs.astype(np.float64)  # [bitter, sweet, umami, other]
    V = tp.shape[0]
    p_bit, p_swt, p_uma, p_oth = tp[:, 0], tp[:, 1], tp[:, 2], tp[:, 3]
    max_p = tp.max(axis=1)
    max_taste_p = tp[:, :3].max(axis=1)
    ent = -np.sum(tp * np.log(np.clip(tp, 1e-12, 1.0)), axis=1)
    norm_ent = ent / np.log(4.0)

    def _dist_row(name: str, arr: np.ndarray, extra_note: str = "") -> dict:
        return {
            "metric": name,
            "n_compounds": V,
            "min": float(arr.min()),
            "q10": float(np.percentile(arr, 10)),
            "q25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "q75": float(np.percentile(arr, 75)),
            "q90": float(np.percentile(arr, 90)),
            "max": float(arr.max()),
            "count_ge_050": int((arr >= 0.50).sum()),
            "pct_ge_050": 100.0 * float((arr >= 0.50).mean()),
            "count_gt_050": int((arr > 0.50).sum()),
            "pct_gt_050": 100.0 * float((arr > 0.50).mean()),
            "count_ge_070": int((arr >= 0.70).sum()),
            "pct_ge_070": 100.0 * float((arr >= 0.70).mean()),
            "virtuous_repo_status": source_status,
            "note": extra_note,
        }

    v_rows = [
        _dist_row("max_p_all4", max_p, "Maximum predicted probability across all 4 classes"),
        _dist_row("p_other", p_oth, "Predicted tasteless/other probability"),
        _dist_row("max_p_tastant_3class", max_taste_p, "max(p_bitter, p_sweet, p_umami)"),
        _dist_row("p_bitter", p_bit, "Bitter probability"),
        _dist_row("p_sweet", p_swt, "Sweet probability"),
        _dist_row("p_umami", p_uma, "Umami probability"),
        _dist_row("normalized_entropy_H4", norm_ent, "Shannon entropy H(p)/log(4) in [0, 1]"),
    ]
    df_virt = pd.DataFrame(v_rows)
    df_virt.to_csv(out_virtuous_csv, index=False)
    logger.info(
        "VirtuousMultiTaste audit (status=%s): p_other>0.50=%.2f%%, high-conf tastant >=0.50=%.2f%%, >=0.70=%.2f%%",
        source_status,
        100.0 * float((p_oth > 0.50).mean()),
        100.0 * float((max_taste_p >= 0.50).mean()),
        100.0 * float((max_taste_p >= 0.70).mean()),
    )
    return df_rt, df_virt
