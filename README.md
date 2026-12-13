# Taste-Informed & Compositional Food Representation Learning

Self-contained code and minimal canonical input datasets for training, evaluating, and reproducing all **146 unsupervised food representation configurations** across **683 FooDB/FlavorDB2 foods** and **55,747 active chemical compounds** (30 taxonomic food categories).

## Repository Layout

```text
.
├── run_model.py                 # Parameterized CLI: train & validate any model combination
├── run_all.py                   # One-command full reproduction of all 146 configs & audits
├── requirements.txt             # Python dependencies
├── data/                        # Minimal canonical input datasets (4 files only)
│   ├── raw/foodb/
│   │   ├── FoodDB.csv
│   │   └── FooDB_predictions.txt
│   ├── processed/presence/
│   │   └── foodname_compound_presence_0_1_filtered.csv
│   └── labels/flavordb/
│       └── filtered_flavordb_clusters_683.txt
├── food_embeddings/             # Domain-organized modeling, evaluation, and audit library
└── tests/
    └── test_release.py          # Standalone verification & leakage-guard test suite
```

> **Taste-channel alignment note:** Always load taste probabilities via `food_embeddings.data.load_dataset()`, which parses the exact channel tokens (`bitter`, `sweet`, `umami`, `other`) directly from `data/raw/foodb/FooDB_predictions.txt`.

## Environment Setup

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

- **GPU note:** Install the CUDA-enabled PyTorch wheel matching your GPU for fast molecular encoding (`DeepChem/ChemBERTa-77M-MTR`, `ibm-research/MoLFormer-XL-both-10pct`) and contrastive `MVC-TasteFormer` training. Pretrained weights are downloaded automatically from HuggingFace Hub on first run and cached locally.
- **CPU note:** Both entry points automatically enforce single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and use memory-mapped `float32` compound matrices (`--workers 6` recommended on 16 GB RAM machines).

---

## 1. Train & Validate Custom Model Combinations (`run_model.py`)

Use `run_model.py` to train, embed, and validate any combination of model family, frozen compound encoder, weighting scheme, applicability-domain confidence gate, dimensionality, metabolomics panel, and evaluation protocol:

```bash
# Confidence-gated sparse 4-view Taste SVD (75D)
python run_model.py --family tfidf_svd --weighting idf_taste --gate soft2 --dim 75

# Frozen MoLFormer-XL with IDF*Taste 4-view pooling + PCA(100)
python run_model.py --family mol_pool --encoder molformer --weighting idf_taste --dim 100

# Bipartite LightGCN (2-hop, 100D) under strictly inductive 3x10 CV
python run_model.py --family bipartite_graph --graph-variant lightgcn --dim 100 --eval-mode inductive

# Confidence-gated MVC-TasteFormer (256D) on GPU
python run_model.py --family mvc_transformer --weighting idf_taste --gate hard050 --k-tokens 64 --epochs 100

# Multimodal Fusion (Taste-TFIDF-100 + MoLFormer PCA-100) on SharedPanel_Top500
python run_model.py --family fusion --fusion-mode joint_pca --dim 100 --panel shared_top500

# 100% Disjoint OOV Transfer (Scenario B) for Frozen MoLFormer-XL with SoftGate2
python run_model.py --family mol_pool --encoder molformer --weighting idf_taste --gate soft2 --dim 0 --eval-mode oov_disjoint
```

### Key `run_model.py` Parameters

| Flag | Choices | Description |
|---|---|---|
| `--family` | `tfidf_svd`, `nmf`, `bipartite_graph`, `mol_pool`, `mvc_transformer`, `cbow`, `fusion`, `density_1d`, `taste_profile_4d` | Model architecture / representation family |
| `--encoder` | `molformer`, `chemberta`, `morgan`, `rdkit2d` | Frozen compound encoder (for `mol_pool`, `mvc_transformer`, `bipartite_graph` GAE, `fusion`) |
| `--graph-variant` | `norm_svd`, `lightgcn`, `gae` | Bipartite graph baseline variant |
| `--weighting` | `none`, `idf`, `taste`, `idf_taste`, `random4v`, `physchem4v` | Compound & 4-view weighting scheme |
| `--gate` | `none`, `soft1`, `soft2`, `ent`, `hard050` | Applicability-domain confidence gate on taste views |
| `--dim` | integer (e.g., `75`, `100`, `200`, `256`, or `0` for no PCA) | Target embedding / SVD / PCA / NMF dimensionality |
| `--k-tokens` | integer (e.g., `32`, `64`, `128`, `256`) | Top-$K$ tokens per view in `mvc_transformer` |
| `--fusion-mode` | `joint_pca`, `concat` | Compositional + molecular fusion strategy |
| `--panel` | `full`, `shared_top200`, `shared_top500`, `freq_per_food200`, `random_m200` | Compound vocabulary panel restriction |
| `--eval-mode` | `transductive`, `inductive`, `oov_disjoint` | Evaluation protocol (strictly leak-free inductive CV or 100% OOV transfer) |

Each run saves `embeddings.npz`, `metrics.json`, and `metrics.csv` under `results/custom_runs/<run_name>/` (or `--output-dir`).

---

## 2. Recreate All Paper Findings (`run_all.py`)

Run the entire end-to-end benchmark (all 146 configurations, statistical tests, OOV stress tests, confidence gating, strictly inductive CV, targeted metabolomics panels, 50-subsample clustering stability, and 199-permutation frequency-stratified tests):

```bash
python run_all.py --workers 6
```

Every stage checkpoints intermediate embeddings and folds under `results/`, so interrupted runs resume automatically. You can also run a fast validation dry-run or specific stages:

```bash
python run_all.py --dry-run
python run_all.py --steps core_benchmark idf_and_mvc --workers 6
```

After completion, all consolidated publication tables are collected in `results/final_tables/`, including:
- `master_all_146_configs.csv` — Unified 146-configuration benchmark table (`CFG_001`–`CFG_146`).
- `conf_gate_summary.csv`, `conf_gate_stats.csv`, `biomarker_artifact_comparison.csv` — Confidence-gated taste weighting and biomarker artifact elimination.
- `perm_test_summary.csv`, `perm_strata_summary.csv` — Frequency-stratified and unrestricted intact taste-profile permutation tests.
- `stability_extended_summary.csv`, `stability_extended_paired.csv`, `missing_stability_paired.csv`, `subsample_density1d_euclidean.csv`, `partition_stability_pairwise.csv` — 50-subsample clustering stability and pairwise partition agreement.
- `inductive_vs_transductive_cv.csv`, `inductive_extended_summary.csv`, `nmf_inductive_diagnostic.csv` — Strictly inductive CV verification and NMF convergence audit.
- `targeted_panels_extended.csv`, `targeted_panels_stats.csv` — Targeted metabolomics panel controls.
- `oov_extended_summary.csv`, `oov_kbs_closing.csv`, `oov_fusion_and_overlap_audit.csv`, `dup_noniso_groups.csv` — OOV transfer, `Concat200` block weight norms, and SMILES overlap.
- `exact_runtime_opt_a.csv`, `virtuous_confidence_audit.csv`, `cbow_audit.csv`, `attention_reranking_audit.csv` — Runtime, taste-confidence, CBOW truncation, and attention reranking audits.

---

## 3. Verification Tests

Run the standalone verification suite (requires zero pre-existing caches or result files):

```bash
pytest -v tests/test_release.py
```
