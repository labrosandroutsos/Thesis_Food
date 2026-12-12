# Food compounds and FlavorDB categories

This MSc project compares two ways of representing foods by their chemical composition. The first records which compounds occur in each food. The second trains Word2Vec on compound lists ordered by predicted taste and combines the bitter, sweet, umami and other vectors. The experiments compare clusters with FlavorDB categories. Later local scripts also use merged categories as classification targets.

This branch preserves the methods at `2e043dc4f8e7b0a9bba9217876708397ed9b87c5`. It also includes separately identified local programs for classification, correspondence analysis and chapter figures. The [scientific audit](docs/scientific-issues.md) explains why some historical scores require care.

## Reproduce a small result

Use Python 3.11.11 from the repository root. This sequence needs only tracked files. It reconstructs two archived tables from two existing label files, without fitting models.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m thesis.check
python -m unittest discover -s tests -v
python -m thesis compare_cluster_files_flavordb_clusterspresence
```

Look in the printed run directory under `correspondence_files/root/`. The regression test compares both CSVs byte-for-byte with the archive. The expected inner join contains 681 foods. Two accents account for the difference from 683.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Understand execution order and original settings | [Reproduction guide](docs/reproduction.md) |
| Check which external files are needed | [Input groups](data/README.md) and [checksums](docs/inputs.tsv) |
| Inspect the old layout, local-only work and migration decisions | [Repository audit](docs/repository-audit.md) |
| Interpret the metrics and assess limitations | [Scientific issues](docs/scientific-issues.md) |
| Review what was actually executed | [Validation](docs/validation.md) |

Use `python -m thesis --list` to see the programs. Pass launcher options before the program name and original program arguments after it. Each invocation reserves a new directory under `results/runs/`. It records the program, arguments, selected input variant and input roots in `run.json`. Use `--from-run` explicitly to reuse generated inputs.

## Layout

| Directory | Purpose |
| --- | --- |
| [thesis](thesis/) | Launcher, path configuration and checksum validation |
| [scripts](scripts/) | Preparation, embeddings, clustering, classification, analysis, figures, legacy tools and prototypes |
| [notebooks](notebooks/) | Seven portable versions of local notebooks, with saved outputs excluded |
| [data](data/README.md) | Raw, reference and processed inputs |
| [models](models/README.md) | Local historical artifacts and their provenance |
| [results](results/README.md) | Historical evidence, isolated reruns and a reserved publication area |
| [requirements](requirements/) | Optional environments for notebooks and model backends |
| [tests](tests/) | Fast numerical, path and archive checks |

**Reproduction boundary.** Git contains the filtered presence matrix and the archived 30-category labels. Full embedding runs require additional local files. The 21-category classifier labels and the two selected result tables used for chapter figures also remain local. Historical seeds and some intermediate preparation steps are unavailable. A clean clone can verify selected outputs, but cannot recreate every experiment from raw data alone.
