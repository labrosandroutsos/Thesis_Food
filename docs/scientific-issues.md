# Scientific issues in the historical implementation

This is an audit of code, data coverage and archived results. It distinguishes observed discrepancies from risks whose effect has not been measured. No label, score, scaling choice, model, random seed or evaluation formula was corrected in the restructuring.

## Reference labels and sample coverage

**The evaluation populations differ.** The binary matrix contains 683 distinct foods and 60,428 distinct compound columns. Every inspected cell is 0 or 1. The archived 30-category FlavorDB file also has 683 unique foods. The inner join in [the presence comparison](../scripts/clustering/compare_clusters_presence_dataset.py) and [the pair comparison](../scripts/clustering/compare_cluster_files_flavordb_clusterspresence.py) retains 681. The matrix contains `Cupuaçu` and `Dragée` where the reference contains `Cupuacu` and `Dragee`. Embedding comparisons include spelling replacements and the selected embedding rows report 683 compared foods. The two selected tables therefore measure slightly different populations.

**An undocumented label transformation lies between stages.** Replaying [the filter](../scripts/preparation/apply_filter_to_flavordb_clusters.py) on the available inputs produced 683 unique foods in 34 groups. The archived 683-food file has 30 groups. In addition to the two spellings, four common names changed groups.

| Food | Replayed filter | Archived reference |
| --- | --- | --- |
| Asparagus | Vegetable Stem | Vegetable |
| Eggs | Animal Product | Meat |
| Elderberry | Fruit-Berry | Berry |
| Vanilla | Fruit Essence | Fruit |

The local classifier reference named `flavordb_merged_clusters_638.txt` contains 683 unique foods in 21 categories. Its smallest group has 9 members. The 30-category file's smallest group has 3. Classifier scores on the merged target and clustering scores on the unmerged target answer different questions.

**Repeated profiles can cross splits.** There are 525 distinct binary feature rows. Of 683 foods, 200 belong to 42 groups with identical profiles. The largest group has 21 foods. Of those 42 groups, 28 contain more than one distinct target among exact name matches. One further profile is shared by Dragée, whose accented name is unmatched, and True seal. Item-level splitting can put identical feature vectors in both partitions. The impact on each reported classifier has not been quantified.

## What the clustering scores measure

- **Macro matching.** The Hungarian routines in the [spectral](../scripts/clustering/compare_clusters_embedding_based_spectral.py) and presence scripts maximize total overlap in a padded contingency table. They exclude matches to dummy rows or columns when averaging precision and recall. They then take the harmonic mean of those two averages. Unmatched groups do not add zero terms to that denominator. This differs from a mean of per-class F1 scores and can favor solutions covering a small subset of classes. The regression test with three true groups and two predicted groups preserves the historical macro value 6/7 and micro value 3/4.
- **Micro matching.** With the padded square assignment, all samples contribute to each denominator. Micro precision, recall and F1 all equal the optimally matched fraction. These columns are algebraically redundant. A selected embedding row reports macro F1 0.553507975, micro F1 0.156661786, ARI 0.000263807 and NMI 0.003645. The macro value alone does not demonstrate global agreement.
- **Noise and distances.** Internal DBSCAN metrics exclude label −1 when noise is present, while reference-based metrics include those items and treat −1 as a label. All-noise configurations are skipped. The default Euclidean silhouette also evaluates some cosine, Manhattan and Jaccard results. Davies–Bouldin and Calinski–Harabasz are calculated on the supplied feature vectors. Internal scores across representations and distance choices require explicit qualification.
- **Pair-comparison warning.** The standalone pair script passes a one-dimensional cluster-label series where an internal metric expects a feature matrix. A broad exception handler prints a warning and omits the internal scores. This was reproduced. The external-metric and correspondence CSVs match the historical bytes.
- **Saved linkage choice.** [The linkage script](../scripts/clustering/check_type_linkage.py) computes several optima. Its saved assignment is hardcoded to single linkage, Jaccard, `maxclust` at 30, despite a comment describing average linkage at 10. The output filename also says “distance”. The requested count need not equal the number of occupied clusters.

## Result selection and provenance

The two local 20-row tables were joined to full grids by configuration including algorithm and cluster count, plus embedding size and window where applicable. F1, ARI, NMI and micro F1 agree within 1e-8 for all 20 rows of each identified source. This establishes numerical consistency with those tables. It does not show how the rows were selected.

| Archived table | Rows | Maximum F1 | Rows tied at maximum | Compared foods |
| --- | ---: | ---: | ---: | ---: |
| Averaged-taste multi-count grid with new distances | 4,400 | 0.553508 | 12 | 683 |
| Addition grid with scaled K-means | 4,400 | 0.547192 | 300 | 683 |
| Unified sum grid | 4,400 | 0.547192 | 40 | 683 |
| Presence multi-count grid | 140 | 0.585612 | 3 | 681 |
| Presence 30-cluster grid | 110 | 0.585612 | 3 | 681 |
| Selected embedding rows | 20 | 0.553508 | 8 | 683 |
| Selected presence rows | 20 | 0.549546 | 4 | 681 |

The selected embedding rows are all spectral and contain only five distinct metric vectors after excluding configuration columns. The presence selection has four spectral, fourteen hierarchical and two K-means rows. Its maximum omits three DBSCAN cosine configurations at epsilon 0.5 and minimum samples 3, 4 and 5, each with three clusters and ten noise points. A selection rule may have excluded them. No reproducible selection step was established. Calling these the unrestricted top 20 would be misleading.

**The correspondence examples do not identify the selected runs.** At size 50, window 7 and spectral count 20 the averaged grid reports F1 0.553508. At the same coordinates the scaled addition grid reports 0.258779 and the unified sum grid 0.241134. [The embedding correspondence script](../scripts/analysis/generate_correspondence_best_embedding_model.py) reads the unified sum file and refits with seed 42. A single refit cannot recover an averaged partition. The two hierarchical correspondence scripts take a set intersection before fitting, reorder the foods and standardize them. The original presence comparison fits the unscaled full matrix before joining the labels. Some printed performance text is hardcoded.

## Statistical and classification risks

1. **Dependent, selected observations.** [The Welch test](../scripts/analysis/perform_t_test.py) compares 20 selected configurations per method. Its means are 0.5493136228 and 0.3920475777, with t = 8.081844953553858 and nominal p = 1.4070284983858826 × 10⁻⁷. The rows reuse the same foods, include ties and represent aggregated configurations. Treating them as independent replications does not support a population-level superiority claim. Other plotting scripts use pooled-variance tests or multiple pairwise tests. The reported p-values depend on those choices.
2. **Test-set selection.** Both local AutoGluon scripts request a leaderboard on test data and take row zero as the best model. Choosing on that leaderboard and reporting its test score reuses the evaluation set. The archived error logs also contain an unsupported fit argument, a timeout and an unavailable fitted model. The number of valid runs must be established per table.
3. **Cross-validation preprocessing.** The feature-engineering prototype fits its transformation pipeline, including supervised selectors for some configurations, on all training rows before calling `cross_validate`. The tuned embedding script also scales training data before internal model selection for applicable models. This can leak validation-fold information into training. The default-CV scripts use pipelines and should be assessed separately.
4. **Transductive features and splits.** Embeddings are trained on the food corpus before classifier splitting. That may be appropriate for a fixed catalogue but cannot establish performance on entirely unseen food representations. Some scripts vary split seeds between configurations or methods. A paired test requires evidence of identical held-out units.
5. **Aggregation and randomness.** Ten-run comparison code samples seeds and drops run IDs and seeds when saving means. Caught exceptions, omitted configurations and missing metrics can change effective sample counts. Multithreaded Word2Vec training, set iteration order, plot jitter and time-bounded AutoML add variation. Repeated hierarchical fits on identical inputs do not supply independent evidence.

## Preparation and reporting risks

The [preprocessing script](../scripts/preparation/thesis_preprocess_foodb.py) joins the compound table and taste predictions by row index. Both parse to 69,309 records, which establishes equal length only. A diagnostic compares compound IDs with compound names, and later merges by compound name can introduce ambiguity. The four ordered files each contain 962 food rows. Several aggregators use the bitter-vector count for all tastes. Equal per-food sequence lengths are assumed by that code.

Some local commentary describes food consumption, a window of four and summary scores that do not match the repository's compound data, tested windows or selected means. A draft also contains qualitative placeholders. These documents remain historical notes. No submitted thesis manuscript or independent sample-level predictions were established as the authority for those claims.

A future scientific branch should first specify the common cohort and label mapping, preserve per-run assignments and seeds, and predefine the evaluation and selection rules. Subsequent comparisons can then separate changes in methodology from changes in data or reporting.
