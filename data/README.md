# Input inventory

The [input manifest](../docs/inputs.tsv) lists 168 file paths and SHA-256 digests in 12 groups. Run `python -m thesis.check` for the six tracked core files. Supply one or more additional group names to check those files too. Use `python -m thesis.check all` for all 168. The check reads bytes without loading models or deserializing pickles.

| Group | Files | Role |
| --- | ---: | --- |
| `core` | 6 | Category JSON, full category text and CSV, archived 30-category labels, filtered matrix and saved single-linkage labels |
| `preparation` | 3 | FooDB compound table, prediction text and local simplified food–compound pairs |
| `training` | 4 | Per-food compound orders for four tastes |
| `filter` | 2 | Reorganized food names and the unfiltered named presence matrix |
| `filter-sg0`, `filter-addition` | 25 each | Full embedding grids before filtering |
| `sg0`, `addition`, `averaged`, `local-sum` | 25 each | Distinct filtered embedding families |
| `classification` | 1 | Locally merged 21-class labels |
| `figures` | 2 | Selected rows from the embedding and presence comparisons |

## Supplying inputs

Place authorized files at their manifest paths, or set `THESIS_DATA_DIR` to a directory containing `raw/`, `reference/` and `processed/`. Set `THESIS_RESULTS_DIR` to an archive containing `clustering_comparison_results/` and the other historical result folders. Each override replaces its entire root. Use a complete tree, including the tracked files needed by that workflow. Paths may contain spaces.

- `raw/foodb/` holds FooDB files. The simplified pair CSV uses commas, the compound table uses semicolons and the prediction text uses tabs.
- `reference/` holds category assignments, alternative label files and matching material. Preserve spellings and punctuation. The historical food splitter treats commas inside parentheses specially.
- `processed/compounds_presence/` contains semicolon-delimited matrices. The filtered matrix uses the first column as its food index.
- `processed/ordered_compounds/` has a food name and a serialized list of ordered compound names per row. The original code uses `ast.literal_eval`.
- `processed/embeddings/` and `processed/embeddings_data/` retain separate filename conventions. Most experiments expect a dataframe with `food_name` and `unified_embedding` columns.

Use pickles only from a trusted source. The manifest identifies the audited copies. It does not establish a right to redistribute them. New data are ignored by default. Some older snapshots were already tracked at the thesis commit. Their contents are unchanged.
