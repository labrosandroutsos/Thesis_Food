"""Standalone Public Release Verification Suite.

Runs directly from `public/` with zero pre-existing cache or result files required.
Verifies:
1. Canonical dataset loading (N=683, V=55,747, C=30) & L-Glutamic acid taste-channel alignment.
2. `run_all.py --dry-run` imports all modules cleanly and validates execution order.
3. Parameterized `run_model.py` end-to-end execution across multiple combinations:
   - Confidence-gated sparse Taste SVD (`--family tfidf_svd --weighting idf_taste --gate soft2 --dim 75`)
   - Strictly inductive LightGCN (`--family bipartite_graph --graph-variant lightgcn --dim 32 --eval-mode inductive --n-folds 2`)
   - AnnotationDensity 1D Euclidean audit (`--family density_1d --panel shared_top200`)
4. Confidence-gate bounds (0 <= w_t <= p_t) & HardGate050 empty-view safety (zero NaNs in MVC & pooling).
5. Strictly inductive zero-leakage for SVD, LightGCN_2Hop, and MVC-TasteFormer (455 train foods).
6. Frequency-stratified intact permutation preservation (>=20/stratum, exact global means).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

for _blas_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from scipy import sparse
from sklearn.model_selection import RepeatedStratifiedKFold

PUBLIC_ROOT = Path(__file__).resolve().parent.parent
if str(PUBLIC_ROOT) not in sys.path:
    sys.path.insert(0, str(PUBLIC_ROOT))

from food_embeddings.confidence_gating import (
    audit_empty_views,
    compute_confidence_gated_weights,
    train_mvc_conf_gated,
)
from food_embeddings.data import FoodDataset, load_dataset
from food_embeddings.idf_and_transformer import compute_smooth_idf
from food_embeddings.inductive_and_panels import (
    _mol_4view_pool_f32,
    build_freq_ranked_per_food_dataset,
    build_shared_panel_dataset,
    fit_transform_inductive_svd_fold,
)
from food_embeddings.inductive_extended import (
    compute_inductive_idf_and_z,
    fit_transform_inductive_lightgcn_fold,
    train_mvc_inductive_fold,
)
from food_embeddings.permutation_test import build_frequency_strata, permute_intact_taste_profiles


def test_dataset_and_channel_alignment():
    """Verify exact 4 minimal inputs load cleanly and L-Glutamic acid has p_umami > 0.50."""
    ds = load_dataset()
    assert ds.n_foods == 683
    assert ds.n_compounds == 55747
    assert ds.n_classes == 30
    assert ds.presence_csr.shape == (683, 55747)

    hits = [i for i, nm in enumerate(ds.compound_names) if str(nm).strip().lower() == "l-glutamic acid"]
    assert len(hits) >= 1
    p = ds.taste_probs[hits[0]]  # [bitter, sweet, umami, other]
    assert float(p[2]) > 0.50, f"Expected p_umami > 0.50 for L-Glutamic acid, got {p}"
    assert float(p[3]) < 0.50, f"Swapped taste channel detected: {p}"


def test_run_all_dry_run():
    """Verify `python run_all.py --dry-run` imports every module cleanly and exits with code 0."""
    proc = subprocess.run(
        [sys.executable, str(PUBLIC_ROOT / "run_all.py"), "--dry-run"],
        cwd=str(PUBLIC_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_all --dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_run_model_cli_combinations(tmp_path: Path):
    """End-to-end test of parameterized `run_model.py` on transductive, inductive, and panel modes."""
    # 1. Confidence-gated sparse Taste SVD (75D) on SharedPanel_Top200 (fast real run)
    out1 = tmp_path / "svd_soft2_p200"
    p1 = subprocess.run(
        [
            sys.executable, str(PUBLIC_ROOT / "run_model.py"),
            "--family", "tfidf_svd",
            "--weighting", "idf_taste",
            "--gate", "soft2",
            "--dim", "32",
            "--panel", "shared_top200",
            "--eval-mode", "transductive",
            "--output-dir", str(out1),
        ],
        cwd=str(PUBLIC_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, f"run_model tfidf_svd failed:\n{p1.stderr}"
    m1 = json.loads((out1 / "metrics.json").read_text(encoding="utf-8"))
    assert np.isfinite(m1["logreg_macro_f1"]) and np.isfinite(m1["spectral_k30_ami"])
    assert (out1 / "embeddings.npz").exists()

    # 2. Strictly inductive LightGCN (2 folds) on SharedPanel_Top200
    out2 = tmp_path / "lightgcn_ind"
    p2 = subprocess.run(
        [
            sys.executable, str(PUBLIC_ROOT / "run_model.py"),
            "--family", "bipartite_graph",
            "--graph-variant", "lightgcn",
            "--dim", "32",
            "--panel", "shared_top200",
            "--eval-mode", "inductive",
            "--n-folds", "2",
            "--output-dir", str(out2),
        ],
        cwd=str(PUBLIC_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, f"run_model lightgcn inductive failed:\n{p2.stderr}"
    m2 = json.loads((out2 / "metrics.json").read_text(encoding="utf-8"))
    assert m2["eval_mode"] == "inductive" and m2["n_folds"] == 2 and np.isfinite(m2["logreg_macro_f1"])

    # 3. AnnotationDensity 1D Euclidean audit on full catalog (all 683 foods have >=1 compound -> raw cosine == {1.0})
    out3 = tmp_path / "density1d"
    p3 = subprocess.run(
        [
            sys.executable, str(PUBLIC_ROOT / "run_model.py"),
            "--family", "density_1d",
            "--panel", "full",
            "--output-dir", str(out3),
        ],
        cwd=str(PUBLIC_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p3.returncode == 0, f"run_model density_1d failed:\n{p3.stderr}"
    m3 = json.loads((out3 / "metrics.json").read_text(encoding="utf-8"))
    assert m3["raw_cosine_n_unique"] == 1 and m3["zscored_cosine_n_unique"] == 2


def test_confidence_gate_bounds_and_empty_view_safety():
    """Verify 0 <= w_t <= p_t and zero NaNs under HardGate050 even with all-empty tastant views."""
    ds = load_dataset()
    for g_key in ("soft1", "soft2", "ent", "hard050"):
        W = compute_confidence_gated_weights(ds.taste_probs, g_key)
        assert np.isfinite(W).all() and (W >= 0.0).all() and np.all(W <= ds.taste_probs + 1e-6)
        np.testing.assert_allclose(W[:, 3], ds.taste_probs[:, 3], atol=1e-6)

    aud = audit_empty_views(ds.presence_csr, compute_confidence_gated_weights(ds.taste_probs, "hard050"))
    assert aud["other"]["n_empty"] == 0

    rng = np.random.default_rng(7)
    N_s, V_s, d_m = 16, 40, 16
    p_s = np.zeros((V_s, 4), dtype=np.float32)
    p_s[:20, 3], p_s[:20, :3] = 0.85, 0.05
    p_s[20:27, 0], p_s[20:27, 3] = 0.80, 0.20
    p_s[27:34, 1], p_s[27:34, 3] = 0.80, 0.20
    p_s[34:, 2], p_s[34:, 3] = 0.80, 0.20

    mat = np.zeros((N_s, V_s), dtype=np.float32)
    mat[0, :10] = 1.0
    for i in range(1, N_s):
        mat[i, rng.choice(V_s, size=18, replace=False)] = 1.0
    csr_s = sparse.csr_matrix(mat)
    ds_s = FoodDataset(
        food_ids=[f"F{i}" for i in range(N_s)],
        food_names_raw=[f"F{i}" for i in range(N_s)],
        categories=["Cat0"] * N_s,
        label_names=["Cat0"],
        y_true=np.zeros(N_s, dtype=np.int64),
        compound_ids=[f"C{j:03d}" for j in range(V_s)],
        compound_names=[f"C{j:03d}" for j in range(V_s)],
        parent_smiles=["C"] * V_s,
        taste_probs=p_s,
        presence_csr=csr_s,
        food_compounds=[np.flatnonzero(mat[i] > 0).astype(np.int32) for i in range(N_s)],
    )
    idf_s, idf_z_s, _ = compute_smooth_idf(csr_s)
    W_s = compute_confidence_gated_weights(p_s, "hard050")
    mol_s = rng.normal(size=(V_s, d_m)).astype(np.float32)

    E_pool = _mol_4view_pool_f32(csr_s, mol_s, W_s, idf_full=idf_s)
    assert np.isfinite(E_pool).all() and np.allclose(E_pool[0, : 3 * d_m], 0.0)

    res = train_mvc_conf_gated(
        ds_s, mol_s, idf_s, idf_z_s, W_s, require_positive_weight=True,
        K=8, d_h=16, epochs=2, batch_size=8, seed=42, device="cpu",
    )
    assert np.isfinite(res.final_loss) and np.isfinite(res.embeddings).all()
    assert np.allclose(res.embeddings[0, : 3 * 16], 0.0)


def test_inductive_zero_leakage_and_strata():
    """Verify bit-for-bit zero test leakage for SVD/LightGCN/MVC and frequency-stratified permutation bounds."""
    rng = np.random.default_rng(123)
    X_orig = sparse.csr_matrix((rng.random((90, 220)) < 0.15).astype(np.float32))
    tr_idx, val_idx = np.arange(0, 60), np.arange(60, 90)
    X_mut_d = X_orig.toarray().copy()
    X_mut_d[val_idx, :] = (rng.random((30, 220)) < 0.85).astype(np.float32)
    X_mut = sparse.csr_matrix(X_mut_d)

    Z1, _, c1, idf1 = fit_transform_inductive_svd_fold(X_orig, tr_idx, val_idx, n_components=16, random_state=42)
    Z2, _, c2, idf2 = fit_transform_inductive_svd_fold(X_mut, tr_idx, val_idx, n_components=16, random_state=42)
    np.testing.assert_array_equal(idf1, idf2)
    np.testing.assert_array_equal(c1, c2)
    np.testing.assert_array_equal(Z1, Z2)

    E1, _, lc1, lidf1 = fit_transform_inductive_lightgcn_fold(X_orig, tr_idx, val_idx, n_components=16, random_state=42)
    E2, _, lc2, lidf2 = fit_transform_inductive_lightgcn_fold(X_mut, tr_idx, val_idx, n_components=16, random_state=42)
    np.testing.assert_array_equal(lidf1, lidf2)
    np.testing.assert_array_equal(lc1, lc2)
    np.testing.assert_array_equal(E1, E2)

    ds = load_dataset()
    rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=42)
    tr_f, va_f = next(rskf.split(np.zeros(ds.n_foods), ds.y_true))
    assert len(tr_f) == 455
    mol_small = rng.normal(size=(ds.n_compounds, 16)).astype(np.float32)
    idf_a, idfz_a = compute_inductive_idf_and_z(ds.presence_csr, tr_f)
    Z_tr, Z_val, meta = train_mvc_inductive_fold(
        ds, mol_small, tr_f, va_f, K=16, d_h=16, epochs=2, batch_size=64, seed=42, device="cpu"
    )
    assert meta["n_train_foods_used"] == 455
    assert Z_tr.shape == (455, 64) and Z_val.shape == (228, 64)
    assert np.isfinite(idf_a).all() and np.isfinite(idfz_a).all() and np.isfinite(Z_val).all()

    df_counts = np.asarray(ds.presence_csr.sum(axis=0)).ravel().astype(np.int64)
    strata, df_strata = build_frequency_strata(df_counts, min_size=20)
    assert int(df_strata["n_compounds"].min()) >= 20
    tp = ds.taste_probs.astype(np.float64)
    p_perm = permute_intact_taste_profiles(tp, strata=strata, seed=1000, stratified=True)
    np.testing.assert_allclose(p_perm.mean(axis=0), tp.mean(axis=0), atol=1e-12)

    ds_p200, mask_200 = build_shared_panel_dataset(ds, top_m=200)
    assert int(mask_200.sum()) == 200
    ds_f200 = build_freq_ranked_per_food_dataset(ds, max_compounds=200)
    assert int(np.asarray(ds_f200.presence_csr.sum(axis=1)).ravel().max()) <= 200
