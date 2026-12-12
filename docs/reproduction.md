# Reproducing the MSc experiments

Start with the [core environment and tests](../README.md#reproduce-a-small-result). Run commands from the checkout root. The [input groups](../data/README.md) identify the files required for each route. Only the small replay in section 1 is a prerequisite for checking the installation. The remaining sections are alternative historical workflows.

## 1. Replay tracked tables

```sh
python -m thesis.check
python -m thesis --run-id categories categories_to_cluster_flavordb
python -m thesis --run-id pairs compare_cluster_files_flavordb_clusterspresence
python -m thesis results_clustering
```

The first program reads `data/raw/categories.json` and writes the unfiltered category text and CSV. The pair comparison uses the archived 30-category FlavorDB file and the saved single-linkage Jaccard assignments. It prints a warning about internal metrics that the historical code could not compute. Compare the two new CSVs in `results/runs/pairs/correspondence_files/root/` with the files of the same name in `results/thesis/correspondence_files/root/`. The third program summarizes an earlier archived grid.

## 2. Establish the data snapshot

`thesis_preprocess_foodb` reads the compound table, predictions and simplified food–compound pairs. It builds intermediate tables in memory. Several export operations are absent or commented out. The supplied scripts do not establish a complete, automatic raw-to-ordered-data pipeline.

```sh
python -m thesis.check preparation
python -m thesis thesis_preprocess_foodb
python -m thesis --run-id refilter apply_filter_to_flavordb_clusters
```

Treat these as diagnostic steps. Use the archived filtered presence matrix and `filtered_flavordb_clusters_683.txt` for the thesis comparison. The filter rerun creates 34 groups. The archived reference has 30 and includes four different assignments and two spelling changes. The separate classifier file `flavordb_merged_clusters_638.txt` contains 683 foods in 21 groups. See [the label audit](scientific-issues.md#reference-labels-and-sample-coverage).

## 3. Presence experiments

```sh
python -m thesis --run-id linkage check_type_linkage
python -m thesis --from-run linkage compare_cluster_files_flavordb_clusterspresence
python -m thesis compare_clusters_presence_dataset
```

The linkage script calculates single, complete and average Jaccard linkage for requested counts 10, 20, 30 and 40. It saves the single-linkage cut at 30. The second command explicitly uses that output. Omit `--from-run linkage` to use the historical assignment.

The presence comparison runs ten repeats. Its active list is `[30]` for K-means, hierarchical and spectral clustering. DBSCAN uses two metrics, 13 epsilon values and four minimum-sample values. The code creates a dense scaled copy and runs jobs in parallel. The 140-row multi-count table used to select the presence figure rows comes from a different historical setting. The current program targets the 110-row 30-cluster archive.

## 4. Word2Vec and filtering

The grid pairs vector sizes 50, 100, 150, 200 and 250 with windows 2, 3, 5, 7 and 10. Training consumes all four ordered tables for 962 foods. Per-taste models combine four vectors in bitter, sweet, umami and other order. Training can use substantial CPU, RAM and disk. To replay analyses from cached embeddings, skip directly to section 5.

| Program | Operation and filename family |
| --- | --- |
| `generate_unified_embeddings` | Train separate models, sum within each taste and concatenate. Writes `embeddings/final_unified_embeddings_{size}_{window}.pkl`. |
| `word_embeddings` | Separate models with within-taste averages. Writes `embeddings_data/*_averaged_taste.pkl` using the `aggregated` prefix. |
| `word_embeddings_all` | Configurable per-taste averages. CLI defaults are CBOW, 5 negative samples and 5 epochs. The committed filter expects CBOW, 15 negatives and 10 epochs. |
| `word_embeddings_unified` | Local source for a single joint model with CBOW, 20 epochs, minimum count 1 and sum aggregation. Its parameterized filenames differ from the earlier unsuffixed unified-model grid. |

To generate the exact *filename family* expected by the committed filter, use the following order.

```sh
python -m thesis.check training filter
python -m thesis --run-id cbow word_embeddings_all --sg 0 --negative 15 --epochs 10
python -m thesis --from-run cbow --run-id filtered-cbow remove_foods_from_embeddings
```

The resulting `sg0` grid is separate from the committed spectral input. For that input the following opt-in sequence connects the existing sum generator with the historical filter. The `addition` option changes only the files read and written. This is a reconstruction of the handoff. Its historical provenance is incomplete.

```sh
python -m thesis.check training filter
python -m thesis --run-id sums generate_unified_embeddings
python -m thesis --variant addition --from-run sums --run-id filtered-sums remove_foods_from_embeddings
python -m thesis --from-run filtered-sums compare_clusters_embedding_based_spectral
```

To use cached unfiltered inputs instead, check `filter filter-sg0` or `filter filter-addition` and omit the upstream run option. The separate `--variant local-averaged` setting restores the edited filter's `unified_model_*_averaged_taste.pkl` paths. Only 13 of those 25 inputs were found. The historical loop stops at the first missing file. The similarly named `average_taste` family is distinct.

## 5. Cluster cached embeddings

```sh
python -m thesis.check addition
python -m thesis compare_clusters_embedding_based
python -m thesis compare_clusters_embedding_based_pca
python -m thesis compare_clusters_embedding_based_spectral
```

These three scripts use the 25 filtered addition pickles. The first is a single comparison. The second tests no PCA and 10, 25, 50 and 100 components. The third uses ten repeats, six requested cluster counts from 10 to 35 in steps of five, K-means, linkage/metric combinations, DBSCAN and RBF spectral clustering. It standardizes features for several methods and keeps original features for cosine. The input file and output name selected by the uncommitted spectral edit are accessible separately.

```sh
python -m thesis.check local-sum
python -m thesis --variant local-sum compare_clusters_embedding_based_spectral
```

Neither spectral command claims to regenerate the averaged-taste table behind the chapter selection. The filename, aggregation and table comparisons are in the [scientific audit](scientific-issues.md).

## 6. Classification and correspondence

Use one optional backend per virtual environment. Install its requirements file with `python -m pip install -r requirements/classification.txt`, substituting the backend filename when necessary. These programs were local additions to the checkout.

| Environment | Programs | Historical settings |
| --- | --- | --- |
| `classification.txt` | `classify_presence_based_sklearn_default_cv`, `classify_embedding_based_sklearn_default_cv` | Ten repeats, 20% stratified holdout, five folds, sampled split seeds. The embedding script uses `averaged`. |
| `classification.txt` | `classify_presence_based_sklearn`, `classify_embedding_based_sklearn` | One presence and five embedding repeats respectively, 20% holdout, five folds |
| `pycaret.txt` | `classify_presence_based`, `classify_embedding_based` | 70/30 presence split and 80/20 embedding split. The embedding script uses `local-sum`. |
| `autogluon.txt` | `classify_presence_based_autogluon`, `classify_embedding_based_autogluon` | Five repeats each. Presence uses 20% holdout and 500 seconds per fit. Embeddings use 30%, 60 seconds and `averaged`. |

```sh
python -m thesis.check classification averaged
python -m thesis classify_presence_based_sklearn_default_cv
python -m thesis classify_embedding_based_sklearn_default_cv
```

The `*_feature_engineering` prototype requires missing text embeddings. The three `generate_correspondence_best_*` commands are independent refits. They use different scaling, subsets or embedding families from some comparison runs. Their printed labels do not establish a match to a saved optimizer state.

## 7. Thesis tables, plots and notebooks

```sh
python -m thesis.check figures
python -m thesis perform_t_test
python -m thesis comprehensive_thesis_plots
for file in scripts/figures/fig_4_*.py
do
    name=$(basename "$file" .py)
    MPLBACKEND=Agg python -m thesis "$name"
done
```

These commands read the two local 20-row selections. The original test script embedded exactly the same CSV cells. Its numerical result is preserved, with [important inferential limitations](scientific-issues.md). The formatting utility only edits copies of the figure programs in a new run.

For interactive use, install `requirements/notebooks.txt`, run `python -m jupyterlab` at the repository root and select the corresponding kernel. Execute the first cell to reserve an output directory, then run cells in order. The AutoGluon notebook also needs that backend. Two invalid originals are retained privately under `notebooks/incomplete/`.

## Run handling

- New names are generated unless `--run-id` is supplied. Choose a fresh name on each repeat. A reused ID fails without replacing a previous result.
- By default all inputs come from the historical roots. With `--from-run NAME`, a matching parent directory in that run takes precedence. Missing members of a partial grid stay missing. Other input directories still come from the historical roots. Only one upstream run is selected.
- Use `THESIS_DATA_DIR` and `THESIS_RESULTS_DIR` for complete alternative input roots. [Input formats](../data/README.md) describe their layout. The checksum command validates the archived inputs, including supplied roots, independently of newly generated runs.
- Capture stdout and stderr separately for long jobs. Some historical programs catch exceptions, skip combinations and still exit successfully. Check grid coverage and the reported data size before interpreting a result.
- The launcher preserves existing randomness and parallel settings. A replay can differ numerically across launches. The archive is the record of historical numbers.
