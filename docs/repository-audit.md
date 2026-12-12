# Repository audit · 12 December 2026

## Baseline and branch decision

The original checkout was on `master`. Git's optional index writes were disabled during inspection. A read-only `git ls-remote --symref` query verified the live references without fetching. No branch, tag or remote update was requested.

| Reference at the start | Full object ID |
| --- | --- |
| Original HEAD, master, origin/master and live master | `2e043dc4f8e7b0a9bba9217876708397ed9b87c5` |
| Local main, origin/main, live main and remote HEAD | `223f8f30397bc2d4c25f0d84dd48b77e7ccb819e` |
| Original master tree | `cac0aec9553498900a5ec5360a6764019e016ef3` |

The verified thesis commit is “new comparisons, regroups” from 12 May 2025. Master was zero commits ahead and zero behind. No local branch commits were missing from the remote-tracking branches. The live remote advertised two heads and no tags. Its default branch, main, contains just an initial `.gitignore` and shares no merge base with master. The two histories contain one and nineteen unique commits respectively. The development branch `refactor/research-structure` starts at the full master SHA above. No main history or uncommitted changes were folded into the base.

A separate linked checkout was created under the managed worktree root. Git worktrees share objects, references and worktree administration. These necessarily changed in the common Git directory. Preservation checks cover the original branch, HEAD, index, differences and checkout contents, excluding the common `.git` directory from the recursive file digest.

## Original state

| State | Count | Significance |
| --- | ---: | --- |
| Tracked, unchanged | 244 | Existing thesis implementation, data, results and documents |
| Tracked, modified and unstaged | 3 | README and two experiment paths |
| Staged | 0 | Original index matched HEAD |
| Untracked | 259 | Later source, notebooks, results, figures, notes, metadata and logs |
| Ignored | 114,932 | Includes 111,353 environment entries and substantial local research artifacts |
| Directories below the checkout | 13,962 | Includes empty experiment directories |
| Total non-directory entries | 115,438 | 41,776,247,046 logical bytes, counting symbolic-link sizes |

The modified README revised the historical directory guide. The modified `compare_clusters_embedding_based_spectral.py` selected the unified sum input and a different CSV output. The modified `remove_foods_from_embeddings.py` selected the unified averaged-taste family for input and output. Those two local choices do not form a single pipeline. The default launcher paths follow master. The opt-in variants preserve each edit independently. The uncommitted README, both scripts and their original diff are retained privately.

### Original layout

```text
Thesis_Food/
  README.md, .gitignore, categories.json
  scripts/                       31 tracked Python files
    misc_scripts/, next_step_scripts/
    local classifiers, analysis, figures, notebooks and predictor artifacts
  foodb/, compounds/, ordered_compounds/, compounds_presence/
  food_data/, food_matches/, clusters/, archive_clusters/, misc_clusters/
  embeddings/, embeddings_data/, models/, AutogluonModels_*/
  clustering_comparison_results/, cl ustering_comparison_results/
  classification_comparison_results/, cluster_comparisons/, cluster_results/
  correspondence_files/, documents/, old_plots/, visualization/
  figures_final/, New Folder With Items/, catboost_info/, .venv/
  root CSVs, plots, Python figure scripts, drafts, extensionless files and logs
```

The previous README mentioned utilities absent from the checkout. Other programs used macOS, Linux, Windows and parent-relative paths. Some ran full experiments at import time, overwrote historical paths or cleaned AutoGluon folders relative to the launching directory. Old ignore rules excluded necessary inputs while exposing ancillary training products. The repository had no environment specification or executable preservation checks.

### New layout

```text
Thesis_Food/
  README.md, .gitignore, .python-version, requirements.txt
  requirements/                  optional backend environments
  thesis/                        launcher, paths and checksum check
  scripts/
    preparation/                 5 programs
    embeddings/                  5 programs
    clustering/                  7 programs
    classification/              9 programs from local sources
    analysis/                    4 correspondence and statistics programs
    figures/                     25 plotting and formatting programs
    legacy/                      9 historical utilities
    exploratory/                 6 prototypes
  notebooks/                     7 validated, output-free notebooks
    incomplete/                  2 private, invalid originals
  data/{raw,reference,processed}/
  models/thesis/                 private model copies
  results/
    thesis/                      preserved archived results
    runs/                        isolated, ignored reruns
    publication/                 reserved for later work
  docs/                          audit, reproduction and input checksums
    thesis/                      historical documents and private notes
  tests/                         regression checks
  .audit/                        local evidence, original copies and verification tools
```

## Inventory and migration

The first commit relocated 245 existing files with identical Git object IDs and modes. Of these, 214 non-Python files remain byte-identical to master. The 31 Python sources were subsequently adapted for execution. The original README and ignore rules remain retrievable by commit. No dataset, model, credential or local experimental output was newly added to the Git history.

The local transfer created independent copies using copy-on-write where supported. All 3,820 destinations were checked against the original SHA-256 digests and Git ignore rules.

| Private location | Files | Contents |
| --- | ---: | --- |
| `data/raw` | 8 | Simplified, grouped and source FooDB material |
| `data/processed` | 323 | Compound tables, orders, presence matrices and embedding caches |
| `data/reference` | 1 | Merged classifier labels |
| `models/thesis` | 748 | Gensim artifacts, word-vector arrays and AutoGluon predictors |
| `results/thesis` | 2,680 | Tables, workbooks, correspondences and original graphics |
| `docs/thesis` | 9 | Drafts, notes and the local working document |
| `notebooks/incomplete` | 2 | Whitespace-only and invalid-JSON notebook files |
| Private pristine source copies | 49 | Three modified originals, 39 untracked Python programs and seven valid notebooks |

Of the 3,771 direct archival copies, 3,562 had been ignored and 209 had been untracked. Another 46 untracked source files were adapted for the branch. Output cells remain in the private originals. Runtime metadata, installed packages, OS files and logs stayed in the original checkout. In particular `logs.log` contains PyCaret diagnostics and may be useful for forensic review. The logs are outside the replay dependencies. The observed package list is recorded separately.

The private inventory identifies 447 groups of identical content across 2,040 research paths. Equal content alone does not establish interchangeable provenance. For example, two differently labelled embedding-size exports have identical hashes, as do several cluster references. All were retained. Ten exact duplicate Python imports were removed. The two literals in the local Welch script matched every cell of the two local CSV files, so the program now reads those inputs. The original literal-containing script is preserved privately.

## Outstanding limitations

- The audited feature caches, 21-class target and chapter selections are unavailable to a remote-only clone. [Input groups](../data/README.md) identify essential local files. The full model archive is optional for cached clustering.
- The edited unified averaged-taste family has only 13 of 25 unfiltered and 13 of 25 filtered files. Size 150 lacks windows 7 and 10. Sizes 200 and 250 lack every window in this family. No similarly named family was substituted.
- Legacy utilities refer to missing `reorganized_clusters.txt`, `final_unified_embeddings_aggregated_100.pkl`, four `embedding_data_<taste>_250.pkl` inputs, four `df_food_dict_<taste>_embeddings_correct.csv` files and `df_filtered_food_50.pkl`. The classifier feature-engineering prototype expects absent `food2vec_embeddings_*d_window*.txt`. The PyTorch prototype references `embeddings_array` after its assignment was commented out.
- Two local notebooks cannot be parsed. `classify_embedding_based_autogluon.ipynb` contains only whitespace. `test_.ipynb` contains invalid escapes. No guessed reconstruction was committed.
- Already tracked compound data and the presence matrix remain in the original history. Redistribution rights and external source versions were not established by this repository audit. Review those rights before wider distribution.
- See [scientific issues](scientific-issues.md) for label provenance, metric behavior, reported figures and statistical limitations. See [validation](validation.md) for executed checks.

## Local review evidence

The ignored `.audit/` directory holds original and final snapshots, the per-path original inventory, the complete mapping, private copy hashes, source comparisons, package checks, test logs and local change lists. It is intentionally excluded from a push. The original file inventory includes every ignored environment entry. The research mapping excludes that environment for readability.
