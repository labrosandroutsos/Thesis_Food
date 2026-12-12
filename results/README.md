# Results

| Location | Meaning |
| --- | --- |
| `thesis/` | Archived tables, assignments, plots and correspondence files. Git tracks material already present at the thesis commit. Local additions are ignored. |
| `runs/<id>/` | Output of one new invocation, including `run.json`, any generated data and model files, and relative side files |
| [publication](publication/README.md) | Reserved for later work on separate branches |

The tables in `thesis/clustering_comparison_results/` cover multiple grids and processing choices. The two local `*best*csv` tables are 20-row selections with a UTF-8 BOM, semicolon delimiters and decimal commas. The full comparison grids use comma delimiters and decimal points. The selections do not cover every algorithm or every tie.

The `thesis/figures/chapter4/` subdirectory preserves the 15 local files formerly in `New Folder With Items/`. Other figure versions stay distinct. The `thesis/legacy/spaced-directory/` path retains the correspondence files from the original directory whose name contained a space inside “clustering”. No copy was chosen as the definitive version merely because its filename looked similar.

No launcher writes to `thesis/` or `publication/`. Existing run IDs are refused. A run directory records an attempt, including failed attempts. Inspect its log and expected outputs before using it as an input.
