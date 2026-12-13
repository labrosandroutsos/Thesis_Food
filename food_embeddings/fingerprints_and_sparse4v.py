"""Final Revision Block 1.1 & 1.2: Morgan/ECFP4 Cheminformatics Baseline & Sparse 4-View Controls.

Strictly isolated under `results/final_revision/`. Never modifies Phase 2, 2.5, or 3 files.
All representations are strictly unsupervised (zero access to FlavorDB2 category labels).
"""

from __future__ import annotations

import logging
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable, Optional

# Set single-threaded BLAS BEFORE NumPy/SciPy imports for Windows spawn workers
for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from scipy import sparse
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import (
    adjusted_mutual_info_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity
from sklearn.preprocessing import normalize

from food_embeddings.data import FoodDataset
from food_embeddings.evaluation import (
    PROBES_COLUMNS,
    RETRIEVAL_COLUMNS,
    _safe_silhouette,
    evaluate_probes,
    evaluate_retrieval,
    hungarian_macro_metrics,
)
from food_embeddings.ablations_and_controls import (
    compute_physchem_4simplex,
    compute_random_4simplex,
)
from food_embeddings.utils import DEFAULT_SEEDS, RESULTS_DIR, l2_normalize

logger = logging.getLogger(__name__)

# Strictly isolated Final Revision directories
FINAL_REV_DIR = RESULTS_DIR / "final_revision"
FINAL_REV_CACHE_DIR = FINAL_REV_DIR / "cache"
FINAL_REV_EMBEDDINGS_DIR = FINAL_REV_CACHE_DIR / "food_embeddings"
FINAL_REV_EVAL_PARTS_DIR = FINAL_REV_CACHE_DIR / "eval_parts"

FINAL_REV_CLUSTERING_COLUMNS = [
    "model_family",
    "variant",
    "seed",
    "algorithm",
    "metric_space",
    "k_requested",
    "k_actual",
    "noise_frac",
    "ari",
    "ami",
    "nmi",
    "mapped_macro_f1",
    "mapped_precision",
    "mapped_recall",
    "silhouette",
    "cosine_silhouette",
]


def ensure_final_rev_dirs(base_dir: Path = FINAL_REV_DIR) -> None:
    """Create strictly isolated Final Revision output and cache directories."""
    for d in (
        base_dir,
        base_dir / "cache",
        base_dir / "cache" / "food_embeddings",
        base_dir / "cache" / "eval_parts",
        base_dir / "cache" / "oov",
        base_dir / "cache" / "density",
    ):
        d.mkdir(parents=True, exist_ok=True)


def save_final_rev_embedding(
    stem: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    cache_dir: Path = FINAL_REV_EMBEDDINGS_DIR,
) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{stem}.npz"
    np.savez_compressed(
        out,
        embeddings=np.asarray(embeddings, dtype=np.float32),
        food_ids=np.asarray(food_ids, dtype=object),
    )
    return out


def load_final_rev_embedding(
    stem: str,
    cache_dir: Path = FINAL_REV_EMBEDDINGS_DIR,
) -> tuple[np.ndarray, list[str]]:
    data = np.load(cache_dir / f"{stem}.npz", allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]


# ---------------------------------------------------------------------------
# Section 3.1: Classical Cheminformatics Baseline — RDKit Morgan/ECFP4 (2048-bit)
# ---------------------------------------------------------------------------


def extract_morgan_ecfp4(
    smiles_list: list[str],
    radius: int = 2,
    fp_size: int = 2048,
    cache_path: Optional[Path] = FINAL_REV_CACHE_DIR / "morgan_ecfp4_2048.npy",
) -> np.ndarray:
    """Compute binary float32 Morgan/ECFP4 fingerprints (V, fp_size) via RDKit."""
    V = len(smiles_list)
    if cache_path is not None and cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (V, fp_size):
            logger.info("Loaded cached Morgan/ECFP4 fingerprints: shape=%s", arr.shape)
            return arr.astype(np.float32, copy=False)

    # Prefer modern rdFingerprintGenerator; fallback cleanly to legacy AllChem if unavailable
    gen = None
    try:
        from rdkit.Chem import rdFingerprintGenerator

        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)
    except Exception:
        from rdkit.Chem import AllChem  # noqa: F401

        gen = None

    fps = np.zeros((V, fp_size), dtype=np.float32)
    buf = np.zeros((fp_size,), dtype=np.int8)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {i}: {smi!r}")
        if gen is not None:
            fp_vec = gen.GetFingerprint(mol)
        else:
            from rdkit.Chem import AllChem

            fp_vec = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=fp_size)
        DataStructs.ConvertToNumpyArray(fp_vec, buf)
        fps[i] = buf

    assert np.isfinite(fps).all(), "Morgan/ECFP4 contains non-finite values!"
    assert np.isin(fps, [0.0, 1.0]).all(), "Morgan/ECFP4 must be strictly binary {0, 1}!"

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, fps)
        logger.info("Cached Morgan/ECFP4 fingerprints (%s) to %s", fps.shape, cache_path)
    return fps


def build_morgan_food_embeddings(
    dataset: FoodDataset,
    morgan_fp: np.ndarray,
    idf: np.ndarray,
    seed: int = 42,
    save_cache: bool = True,
    cache_dir: Path = FINAL_REV_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build all 6 Morgan/ECFP4 food-level representations matching Family 3a Eq. (4).

    Variants (model_family='MorganECFP4'):
      1. Morgan_MeanPool (2048D)
      2. Morgan_IDFPool (2048D)
      3. Morgan_TasteWeightedPool (8192D, per-view L2-normalized)
      4. Morgan_IDFTastePool (8192D, per-view L2-normalized)
      5. Morgan_IDFTastePool_PCA100 (100D, centered PCA on L2-normalized IDFTastePool)
      6. Morgan_IDFTastePool_PCA200 (200D, centered PCA on L2-normalized IDFTastePool)
    """
    X_bin = dataset.presence_csr.astype(np.float64)
    E = np.asarray(morgan_fp, dtype=np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    tp_64 = dataset.taste_probs.astype(np.float64)

    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. MeanPool (2048D)
    counts = np.asarray(X_bin.sum(axis=1)).ravel() + 1e-8
    U_mean = ((X_bin @ E) / counts[:, None]).astype(np.float32)
    outputs[("MorganECFP4", "Morgan_MeanPool", seed)] = U_mean

    # 2. IDFPool (2048D)
    W_idf = X_bin.multiply(idf_64).tocsr()
    denom_idf = np.asarray(W_idf.sum(axis=1)).ravel() + 1e-8
    U_idf = ((W_idf @ E) / denom_idf[:, None]).astype(np.float32)
    outputs[("MorganECFP4", "Morgan_IDFPool", seed)] = U_idf

    # 3. TasteWeightedPool (8192D, row-wise L2-normalized per view)
    tw_blocks = []
    for t in range(4):
        W_t = X_bin.multiply(tp_64[:, t]).tocsr()
        denom_t = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U_t = ((W_t @ E) / denom_t[:, None]).astype(np.float32)
        tw_blocks.append(l2_normalize(U_t))
    U_tw = np.concatenate(tw_blocks, axis=1).astype(np.float32)
    outputs[("MorganECFP4", "Morgan_TasteWeightedPool", seed)] = U_tw

    # 4. IDFTastePool (8192D, row-wise L2-normalized per view)
    idft_blocks = []
    for t in range(4):
        W_t = X_bin.multiply(idf_64 * tp_64[:, t]).tocsr()
        denom_t = np.asarray(W_t.sum(axis=1)).ravel() + 1e-8
        U_t = ((W_t @ E) / denom_t[:, None]).astype(np.float32)
        idft_blocks.append(l2_normalize(U_t))
    U_idft = np.concatenate(idft_blocks, axis=1).astype(np.float32)
    outputs[("MorganECFP4", "Morgan_IDFTastePool", seed)] = U_idft

    # 5 & 6. Unsupervised PCA(100) and PCA(200) on L2-normalized Morgan_IDFTastePool
    U_idft_l2 = l2_normalize(U_idft).astype(np.float64)
    for d in (100, 200):
        eff_d = min(d, U_idft_l2.shape[0] - 1, U_idft_l2.shape[1])
        pca = PCA(n_components=eff_d, whiten=False, random_state=seed)
        Z_pca = pca.fit_transform(U_idft_l2).astype(np.float32)
        outputs[("MorganECFP4", f"Morgan_IDFTastePool_PCA{d}", seed)] = Z_pca

    if save_cache:
        for (fam, var, s), arr in outputs.items():
            save_final_rev_embedding(f"{fam}__{var}__seed{s}", arr, dataset.food_ids, cache_dir=cache_dir)
            logger.info("Cached %s::%s shape=%s", fam, var, arr.shape)

    return outputs


# ---------------------------------------------------------------------------
# Section 3.2: Sparse 4-View Non-Taste Controls (Random4V & PhysChem4V TF-IDF SVD)
# ---------------------------------------------------------------------------


def build_sparse_4view_block_matrix(
    presence_csr: sparse.csr_matrix,
    idf: np.ndarray,
    simplex_4: np.ndarray,
) -> tuple[sparse.csr_matrix, list[sparse.csr_matrix]]:
    """Construct 4-block row-wise L2-normalized sparse matrix [M_1 || M_2 || M_3 || M_4].

    M_t[f, c] = X_{f, c} * idf(c) * w_t(c), then row-wise L2-normalized per block t.
    Strictly unsupervised (zero label parameters).
    """
    X_bin = presence_csr.astype(np.float64)
    idf_64 = np.asarray(idf, dtype=np.float64)
    W4 = np.asarray(simplex_4, dtype=np.float64)
    assert W4.shape == (X_bin.shape[1], 4), f"Expected simplex shape ({X_bin.shape[1]}, 4), got {W4.shape}"

    view_mats: list[sparse.csr_matrix] = []
    for t in range(4):
        M_t = X_bin.multiply(idf_64 * W4[:, t]).tocsr()
        M_t = normalize(M_t, norm="l2", axis=1)
        view_mats.append(M_t)
    M_stacked = sparse.hstack(view_mats, format="csr")
    return M_stacked, view_mats


def build_sparse_4view_nontaste_controls(
    dataset: FoodDataset,
    idf: np.ndarray,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    dims: tuple[int, ...] = (75, 100),
    save_cache: bool = True,
    cache_dir: Path = FINAL_REV_EMBEDDINGS_DIR,
) -> dict[tuple[str, str, int], np.ndarray]:
    """Build Random4V_TFIDF_SVD_d{75,100} (5 seeds) and PhysChem4V_TFIDF_SVD_d{75,100} (seed=42)."""
    outputs: dict[tuple[str, str, int], np.ndarray] = {}

    # 1. Random Dirichlet(1,1,1,1) 4-view sparse controls across 5 seeds
    for s in seeds:
        need = [
            d for d in dims
            if not (save_cache and (cache_dir / f"Baseline__Random4V_TFIDF_SVD_d{d}__seed{s}.npz").exists())
        ]
        if not need:
            for d in dims:
                var = f"Random4V_TFIDF_SVD_d{d}"
                Z, fids = load_final_rev_embedding(f"Baseline__{var}__seed{s}", cache_dir=cache_dir)
                assert fids == dataset.food_ids
                outputs[("Baseline", var, s)] = Z
            continue

        R = compute_random_4simplex(dataset.n_compounds, seed=s)
        M_stacked, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, R)
        for d in dims:
            var = f"Random4V_TFIDF_SVD_d{d}"
            stem = f"Baseline__{var}__seed{s}"
            eff_d = min(d, M_stacked.shape[0] - 1, M_stacked.shape[1] - 1)
            svd = TruncatedSVD(n_components=eff_d, random_state=42)
            Z = svd.fit_transform(M_stacked).astype(np.float32)
            outputs[("Baseline", var, s)] = Z
            if save_cache:
                save_final_rev_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
            logger.info(
                "Built Baseline::%s seed=%d shape=%s (var=%.4f)",
                var, s, Z.shape, float(svd.explained_variance_ratio_.sum()),
            )

    # 2. RDKit PhysChem 4-view sparse controls (deterministic, seed=42)
    Q = compute_physchem_4simplex(dataset.parent_smiles)
    M_phys, _ = build_sparse_4view_block_matrix(dataset.presence_csr, idf, Q)
    for d in dims:
        var = f"PhysChem4V_TFIDF_SVD_d{d}"
        stem = f"Baseline__{var}__seed42"
        if save_cache and (cache_dir / f"{stem}.npz").exists():
            Z, fids = load_final_rev_embedding(stem, cache_dir=cache_dir)
            assert fids == dataset.food_ids
            outputs[("Baseline", var, 42)] = Z
            continue
        eff_d = min(d, M_phys.shape[0] - 1, M_phys.shape[1] - 1)
        svd = TruncatedSVD(n_components=eff_d, random_state=42)
        Z = svd.fit_transform(M_phys).astype(np.float32)
        outputs[("Baseline", var, 42)] = Z
        if save_cache:
            save_final_rev_embedding(stem, Z, dataset.food_ids, cache_dir=cache_dir)
        logger.info(
            "Built Baseline::%s shape=%s (var=%.4f)",
            var, Z.shape, float(svd.explained_variance_ratio_.sum()),
        )

    return outputs


# ---------------------------------------------------------------------------
# Evaluation of Block 1 New Representations (Probes + Retrieval + Spectral Cosine AMI)
# ---------------------------------------------------------------------------


def evaluate_spectral_cosine_with_ami(
    X: np.ndarray,
    y_true: np.ndarray,
    model_family: str,
    variant: str,
    seed: int,
    n_true_classes: int,
    k_values: Iterable[int] = (10, 15, 20, 25, 30, 35),
) -> list[dict]:
    """Run single-partition spectral_cosine clustering across k_values with AMI + cosine_silhouette."""
    X_l2 = l2_normalize(np.asarray(X, dtype=np.float32)).astype(np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    N = X_l2.shape[0]
    D_cos = np.clip(cosine_distances(X_l2), 0.0, 2.0)
    np.fill_diagonal(D_cos, 0.0)
    S_cos = np.clip((1.0 + cosine_similarity(X_l2)) / 2.0, 0.0, 1.0)
    np.fill_diagonal(S_cos, 1.0)

    rows: list[dict] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k in k_values:
            if not (2 <= int(k) < N):
                continue
            y_pred = SpectralClustering(
                n_clusters=int(k),
                affinity="precomputed",
                assign_labels="kmeans",
                random_state=42,
            ).fit_predict(S_cos)
            ari = float(adjusted_rand_score(y_true, y_pred))
            ami = float(adjusted_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
            nmi = float(normalized_mutual_info_score(y_true, y_pred, average_method="arithmetic"))
            mf1, mprec, mrec = hungarian_macro_metrics(y_true, y_pred, n_true_classes=n_true_classes)
            sil = _safe_silhouette(D_cos, y_pred, metric="precomputed")
            rows.append(
                {
                    "model_family": model_family,
                    "variant": variant,
                    "seed": int(seed),
                    "algorithm": "spectral_cosine",
                    "metric_space": "cosine",
                    "k_requested": int(k),
                    "k_actual": int(len(np.unique(y_pred[y_pred >= 0]))),
                    "noise_frac": 0.0,
                    "ari": ari,
                    "ami": ami,
                    "nmi": nmi,
                    "mapped_macro_f1": mf1,
                    "mapped_precision": mprec,
                    "mapped_recall": mrec,
                    "silhouette": sil,
                    "cosine_silhouette": sil,
                }
            )
    return rows


def _eval_final_rev_worker(
    fam: str,
    var: str,
    seed: int,
    emb_path: str,
    expected_food_ids: list[str],
    y_true: np.ndarray,
    n_classes: int,
    checkpoint_path: str,
) -> tuple[list[dict], dict, list[dict]]:
    cp = Path(checkpoint_path)
    if cp.exists():
        with open(cp, "rb") as fh:
            cached = pickle.load(fh)
        return cached["probes"], cached["retrieval"], cached["clustering"]

    data = np.load(emb_path, allow_pickle=True)
    X = data["embeddings"].astype(np.float32)
    fids = [str(x) for x in data["food_ids"].tolist()]
    assert fids == expected_food_ids, f"food_id alignment mismatch in {emb_path}"

    p_rows = evaluate_probes(
        X=X,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        n_splits=3,
        n_repeats=10,
        cv_random_state=42,
    )
    ret = evaluate_retrieval(X, y_true)
    r_row = {
        "model_family": fam,
        "variant": var,
        "seed": int(seed),
        "p_at_5": ret["p_at_5"],
        "r_at_10": ret["r_at_10"],
        "map": ret["map"],
    }
    c_rows = evaluate_spectral_cosine_with_ami(
        X=X,
        y_true=y_true,
        model_family=fam,
        variant=var,
        seed=seed,
        n_true_classes=n_classes,
        k_values=(10, 15, 20, 25, 30, 35),
    )

    cp.parent.mkdir(parents=True, exist_ok=True)
    tmp = cp.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        pickle.dump({"probes": p_rows, "retrieval": r_row, "clustering": c_rows}, fh)
    tmp.replace(cp)
    return p_rows, r_row, c_rows


def evaluate_final_rev_controls(
    dataset: FoodDataset,
    n_workers: int = 8,
    embeddings_dir: Path = FINAL_REV_EMBEDDINGS_DIR,
    eval_parts_dir: Path = FINAL_REV_EVAL_PARTS_DIR,
    out_dir: Path = FINAL_REV_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all new Final Revision representations (6 Morgan + 12 Sparse 4-view controls)."""
    items: list[tuple[tuple[str, str, int], Path]] = []
    for p in sorted(embeddings_dir.glob("*.npz")):
        parts = p.stem.split("__")
        if len(parts) != 3 or not parts[2].startswith("seed"):
            continue
        fam, var, seed_s = parts
        items.append(((fam, var, int(seed_s[len("seed") :])), p))

    logger.info("Evaluating %d Final Revision Block 1 models with %d workers...", len(items), n_workers)
    p_all: list[dict] = []
    r_all: list[dict] = []
    c_all: list[dict] = []

    if n_workers <= 1 or len(items) <= 1:
        for (fam, var, seed), p in items:
            cp = eval_parts_dir / f"{fam}__{var}__seed{seed}.pkl"
            pr, rr, cr = _eval_final_rev_worker(
                fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, str(cp)
            )
            p_all.extend(pr)
            r_all.append(rr)
            c_all.extend(cr)
    else:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(items))) as ex:
            futs = {}
            for (fam, var, seed), p in items:
                cp = eval_parts_dir / f"{fam}__{var}__seed{seed}.pkl"
                futs[
                    ex.submit(
                        _eval_final_rev_worker,
                        fam, var, seed, str(p), dataset.food_ids, dataset.y_true, dataset.n_classes, str(cp),
                    )
                ] = (fam, var, seed)
            done = 0
            for fut in as_completed(futs):
                pr, rr, cr = fut.result()
                p_all.extend(pr)
                r_all.append(rr)
                c_all.extend(cr)
                done += 1
                logger.info("Block 1 eval progress: %d / %d (%s)", done, len(items), futs[fut][1])

    df_p = pd.DataFrame(p_all, columns=PROBES_COLUMNS).sort_values(
        ["model_family", "variant", "seed", "probe_type", "fold_id"]
    ).reset_index(drop=True)
    df_r = pd.DataFrame(r_all, columns=RETRIEVAL_COLUMNS).sort_values(
        ["model_family", "variant", "seed"]
    ).reset_index(drop=True)
    df_c = pd.DataFrame(c_all, columns=FINAL_REV_CLUSTERING_COLUMNS).sort_values(
        ["model_family", "variant", "seed", "k_requested"]
    ).reset_index(drop=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    df_p.to_csv(out_dir / "probes_final_rev.csv", index=False)
    df_r.to_csv(out_dir / "retrieval_final_rev.csv", index=False)
    df_c.to_csv(out_dir / "clustering_final_rev.csv", index=False)
    logger.info(
        "Saved Block 1 tables: probes=%d, retrieval=%d, clustering=%d rows.",
        len(df_p), len(df_r), len(df_c),
    )
    return df_p, df_r, df_c
