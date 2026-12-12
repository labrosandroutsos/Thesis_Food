# Validation · 12 December 2026

These results describe the audit machine and the archived inputs at refactor time. The [reproduction guide](reproduction.md) lists the available commands. The [scientific audit](scientific-issues.md) separates reproducibility from interpretation.

## Evidence

| Check | Observed outcome |
| --- | --- |
| Original Git base | Live master, local master and origin/master agreed on `2e043dc4f8e7b0a9bba9217876708397ed9b87c5`. The branch was created from that object. |
| First commit | 245 exact renames. Every relocated mode and Git object matched its source. Only the ignore file changed in content. |
| Private copies | 3,820 independent files verified against original SHA-256 values. No symlink or hard link to an original. Every destination is Git-ignored. |
| Clean core installation | 24 pinned wheels installed in a new Python 3.11.11 environment on macOS ARM64. `pip check` reported no broken requirements. |
| Input verification | All 168 audited inputs passed SHA-256 checks locally. A tracked-only export passed the six-file core check and correctly reported both figure tables as missing. |
| Tests | All eight passed in the full checkout and again in a Git archive export without local data. |
| Code and notebooks | All 70 programs compiled. Seven valid notebooks passed nbformat validation and code-cell compilation. No notebook outputs were included in Git. |
| Import sweep | 66 of 70 programs imported using the observed thesis environment. The four optional failures are detailed below. |
| Tracked result replay | The unfiltered category text and CSV and the pair comparison metrics and correspondence CSV matched all four archived files byte-for-byte. The inherited warning about internal metrics remains visible. |
| Filtering | 683 foods in 34 regenerated categories versus 30 archived. The archived reference was retained. |
| Figures | All 15 chapter scripts produced valid PNGs. The comprehensive plotting command produced nine further PNGs. The original archive remained unchanged. |

## Direct code comparisons

- The baseline definitions were read directly from the master commit. With fixed synthetic input (52 rows, six features, seven reference groups, data seed 515, evaluator seed 82), the presence evaluator returned 85 rows × 24 columns. The embedding evaluator returned 139 × 26. Exact dataframe comparisons, including missing values, passed for each pair. The small fixture exercises code behavior and makes no claim about model performance.
- The per-taste averaging functions in `word_embeddings` and `word_embeddings_all` and the summation function in `generate_unified_embeddings` each matched their original 16-element output exactly.
- The two complete 20-row tables embedded in the original local Welch script matched the on-disk cells. The historical and updated scripts printed identical results. Figure 4.2 printed identical statistics and produced identical bytes when its original local source was run with the same inputs and environment as the updated source.
- A syntax-tree comparison used master for the 31 tracked programs and original local copies for 39 further programs and seven notebooks. It accounted for path expressions, the launcher, execution guards, notebook setup, import deduplication and the verified CSV substitution. Seventy-four matched after normalization. The other three were reviewed separately. Figures 4.6 and 4.7 passed an unsupported `ha` keyword to `tick_params`. Both already set alignment on each label. The redundant keyword was removed. The formatter now works on copies and no longer adds the invalid argument.
- The 15 chapter PNGs differ in binary content from their archived counterparts. In the Figure 4.2 control both implementations produced 243,979 bytes at 4,746 × 1,764 pixels. The archived PNG has 243,212 bytes at 4,750 × 1,768 pixels. All identify Matplotlib 3.7.5. The precise historical rendering context is unknown. Two other figures use random jitter.

## Environment and scope limits

The observed environment contained 264 distributions. Its `pip check` found two conflicts. Node2Vec 0.5.0 requires joblib at least 1.4 while the historical install has 1.3.2. Torchaudio 2.7.0 requires torch 2.7.0 while torch is 2.6.0. Neither package is required for the core tests.

`visualize_clusters` and `cluster_embeddings` could not import UMAP. The latter also needs HDBSCAN. `autoencoder_try` and `pytorch_try` could not import TensorFlow. The exploratory requirements give provisional ranges for these absent packages in a separate environment. Optional backends were not installed from scratch or trained. The original shared environment was left unchanged.

No full Word2Vec training, ten-repeat scientific sweep, AutoML fit, publication experiment or end-to-end notebook execution was performed. Untrusted serialized models were never loaded during verification. The local input checks establish file identity, not the validity of the scientific assumptions or the ability to recreate missing historical seeds.

## Preservation method

The baseline records every path outside Git's administrative directory, status, mode, size, nanosecond modification time and SHA-256 content digest. Symbolic links are hashed by target text and directories by metadata. Sorted tuples are serialized to compact ASCII JSON and hashed. The main index, binary diff and NUL-delimited full status including untracked and ignored files are hashed separately. Access times, extended attributes and the internals of the shared Git database are outside the comparison. The private audit bundle contains the before and after records and exhaustive file lists.

## Final checkout comparison

The original checkout remained on `master` at `2e043dc4f8e7b0a9bba9217876708397ed9b87c5`. Local and live remote master still matched. The original index, status including ignored paths, and unstaged binary diff matched the pre-worktree hashes. All three original unstaged edits and all 259 untracked files were preserved.

**One metadata file changed.** The root `.DS_Store` had a different content digest and modification time. Its size remained 40,964 bytes. The audit cannot identify the writer. No restoration was attempted because it would require writing to the original checkout. A claim of complete byte identity for the whole working directory would therefore be incorrect.

Both manifests have exactly 129,400 paths outside Git administration. The other 115,437 non-directory entries and all 13,962 directories agree on every recorded field. The per-path comparison includes all research files, model artifacts and local edits. Excluding only that single root metadata file gives the same SHA-256 on both sides, `4360952ce9179a5737a77cbd5ca0e54868a6fa38d0e61b0a4c8ce0af24b7d66b`. This comparison uses sorted path records from the TSVs, each serialized as compact JSON with sorted keys, ASCII escaping, string values and one newline per record. The original full digests, including the exception, are retained in the private evidence.
