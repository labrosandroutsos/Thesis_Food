"""Canonical data loader for FooDB + FlavorDB2 (683 foods x 55,747 active compounds).

Fixes legacy thesis data bugs without modifying any legacy file:
1. Parses FooDB_predictions.txt by explicit token labels (Bitter, Sweet, Other, Umami)
   to eliminate the legacy umami <-> other column swap, verified by assertions.
2. Reads SMILES strictly from FoodDB.csv's `Parent_SMILES` column (ignoring shifted
   `moldb_*` columns).
3. Applies global diacritic normalization (e.g., Cupuaçu -> Cupuacu, Dragée -> Dragee)
   and paren-aware FlavorDB2 cluster parsing so all 683 foods align 100% by food_id.
"""

from __future__ import annotations

import csv
import logging
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import sparse

from food_embeddings.utils import (
    CACHE_DIR,
    FLAVORDB_CLUSTERS_PATH,
    FOODB_CSV_PATH,
    FOODB_PREDICTIONS_PATH,
    PRESENCE_CSV_PATH,
    TASTE_NAMES,
    ensure_dirs,
)

logger = logging.getLogger(__name__)


def normalize_food_name(name: str) -> str:
    """Normalize diacritics (NFKD -> ASCII) and collapse whitespace."""
    norm = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    return " ".join(norm.strip().split())


def _split_outside_parens(line: str) -> list[str]:
    """Split a comma-separated line while preserving commas inside parentheses."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in line:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                items.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def parse_foodb_predictions(path: Path = FOODB_PREDICTIONS_PATH) -> np.ndarray:
    """Parse VirtuousMultiTaste predictions by explicit label tokens.

    Returns array of shape (69309, 4) with columns ordered strictly as:
        ['bitter', 'sweet', 'umami', 'other']
    """
    token_to_col = {
        "bitter": 0,
        "sweet": 1,
        "umami": 2,
        "other": 3,
    }
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_idx, raw in enumerate(fh):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 8:
                raise ValueError(
                    f"Unexpected token count ({len(parts)}) at line {line_idx + 1} of {path}"
                )
            vec = [0.0, 0.0, 0.0, 0.0]
            seen = set()
            for j in range(0, 8, 2):
                label = parts[j].strip().lower()
                if label not in token_to_col:
                    raise ValueError(f"Unknown taste token '{parts[j]}' at line {line_idx + 1}")
                val = float(parts[j + 1])
                vec[token_to_col[label]] = val
                seen.add(label)
            if len(seen) != 4:
                raise ValueError(f"Missing taste token(s) at line {line_idx + 1}: {seen}")
            rows.append(vec)

    probs = np.asarray(rows, dtype=np.float64)
    # Mandatory integrity assertions per Phase 2 specification
    row_sums = probs.sum(axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6), (
        f"Taste probability sums deviate from 1.0: min={row_sums.min()}, max={row_sums.max()}"
    )
    mean_umami = float(probs[:, 2].mean())
    mean_other = float(probs[:, 3].mean())
    assert abs(mean_umami - 0.0611) < 1e-3, (
        f"Expected mean(umami) ≈ 0.0611, got {mean_umami:.6f} (possible umami/other swap!)"
    )
    assert abs(mean_other - 0.5352) < 1e-3, (
        f"Expected mean(other) ≈ 0.5352, got {mean_other:.6f} (possible umami/other swap!)"
    )
    return probs.astype(np.float32)


def parse_flavordb_clusters(path: Path = FLAVORDB_CLUSTERS_PATH) -> dict[str, str]:
    """Parse FlavorDB2 30-category cluster file into {normalized_food_name: category}."""
    food_to_cat: dict[str, str] = {}
    current_cat: Optional[str] = None
    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("Cluster ") and line.endswith(":"):
                current_cat = line[len("Cluster ") : -1].strip()
            else:
                if current_cat is None:
                    raise ValueError(f"Found food entries before any Cluster header: {line[:60]}")
                for food in _split_outside_parens(line):
                    norm = normalize_food_name(food)
                    if norm in food_to_cat:
                        raise ValueError(
                            f"Duplicate normalized food '{norm}' in {path} "
                            f"({food_to_cat[norm]} vs {current_cat})"
                        )
                    food_to_cat[norm] = current_cat
    return food_to_cat


@dataclass
class FoodDataset:
    """Canonical aligned dataset for all Phase 2 experiments (683 foods x 55,747 compounds)."""

    # Food-level fields (length N=683, strictly sorted by canonical food_id)
    food_ids: list[str]
    food_names_raw: list[str]
    categories: list[str]
    label_names: list[str]
    y_true: np.ndarray  # shape (683,), int64 indices into label_names

    # Compound-level fields (length V=55,747 active compounds in F_eval)
    compound_ids: list[str]  # FooDB public_id (e.g., FDB000004)
    compound_names: list[str]
    parent_smiles: list[str]
    taste_probs: np.ndarray  # shape (55747, 4), float32: [bitter, sweet, umami, other]

    # Food-compound incidence
    presence_csr: sparse.csr_matrix  # shape (683, 55747), float32 binary {0, 1}
    food_compounds: list[np.ndarray]  # length 683, each int32 array of compound indices C(f)

    # Convenience aliases for spec compatibility (F_all == F_eval == 683 per Decision #1)
    @property
    def n_foods(self) -> int:
        return len(self.food_ids)

    @property
    def n_compounds(self) -> int:
        return len(self.compound_ids)

    @property
    def n_classes(self) -> int:
        return len(self.label_names)

    @property
    def F_all(self) -> list[str]:
        return self.food_ids

    @property
    def F_eval(self) -> list[str]:
        return self.food_ids

    def get_canonical_smiles(
        self,
        isomeric: bool = True,
        use_cache: bool = True,
    ) -> list[str]:
        """Return RDKit canonical SMILES for all active compounds (cached to results/cache/)."""
        ensure_dirs()
        tag = "iso" if isomeric else "noniso"
        cache_path = CACHE_DIR / f"canonical_smiles_{tag}.npz"
        if use_cache and cache_path.exists():
            cached = np.load(cache_path, allow_pickle=True)
            cached_ids = [str(x) for x in cached["compound_ids"].tolist()]
            if cached_ids == self.compound_ids:
                return [str(x) for x in cached["smiles"].tolist()]

        from rdkit import Chem, RDLogger

        RDLogger.DisableLog("rdApp.*")
        canonical: list[str] = []
        invalid_count = 0
        for smi in self.parent_smiles:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                invalid_count += 1
                canonical.append(smi)
            else:
                canonical.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric))

        assert invalid_count == 0, f"Found {invalid_count} invalid Parent_SMILES!"
        if use_cache:
            np.savez_compressed(
                cache_path,
                compound_ids=np.asarray(self.compound_ids, dtype=object),
                smiles=np.asarray(canonical, dtype=object),
            )
        logger.info("Canonicalized %d SMILES (isomeric=%s, 0 invalid).", len(canonical), isomeric)
        return canonical

    def subset(self, indices: np.ndarray) -> "FoodDataset":
        """Create a cleanly aligned food subset (used for smoke tests)."""
        idx = np.asarray(indices, dtype=np.int64)
        sub_csr = self.presence_csr[idx].tocsr()
        col_counts = np.asarray(sub_csr.sum(axis=0)).ravel()
        active_cols = np.flatnonzero(col_counts > 0)
        sub_csr = sub_csr[:, active_cols].tocsr()

        sub_food_ids = [self.food_ids[i] for i in idx]
        sub_raw = [self.food_names_raw[i] for i in idx]
        sub_cats = [self.categories[i] for i in idx]
        sub_label_names = sorted(set(sub_cats))
        cat_to_idx = {c: i for i, c in enumerate(sub_label_names)}
        sub_y = np.asarray([cat_to_idx[c] for c in sub_cats], dtype=np.int64)

        sub_fc = [
            sub_csr.indices[sub_csr.indptr[r] : sub_csr.indptr[r + 1]].astype(np.int32)
            for r in range(len(idx))
        ]
        return FoodDataset(
            food_ids=sub_food_ids,
            food_names_raw=sub_raw,
            categories=sub_cats,
            label_names=sub_label_names,
            y_true=sub_y,
            compound_ids=[self.compound_ids[c] for c in active_cols],
            compound_names=[self.compound_names[c] for c in active_cols],
            parent_smiles=[self.parent_smiles[c] for c in active_cols],
            taste_probs=self.taste_probs[active_cols].copy(),
            presence_csr=sub_csr,
            food_compounds=sub_fc,
        )


def load_dataset(
    foodb_csv: Path = FOODB_CSV_PATH,
    predictions_txt: Path = FOODB_PREDICTIONS_PATH,
    presence_csv: Path = PRESENCE_CSV_PATH,
    clusters_txt: Path = FLAVORDB_CLUSTERS_PATH,
) -> FoodDataset:
    """Load and validate the canonical 683-food x 55,747-compound dataset."""
    logger.info("Loading FooDB metadata and VirtuousMultiTaste predictions...")
    foodb = pd.read_csv(
        foodb_csv,
        sep=";",
        usecols=["public_id", "name", "Parent_SMILES"],
        dtype=str,
        keep_default_na=False,
    )
    probs_all = parse_foodb_predictions(predictions_txt)
    assert len(foodb) == len(probs_all) == 69309, (
        f"Row mismatch: FoodDB.csv={len(foodb)}, FooDB_predictions.txt={len(probs_all)}"
    )

    # Map compound name -> row index in FoodDB (verified 1-to-1 unique across 69,309 rows)
    name_to_fdb_idx: dict[str, int] = {}
    for idx, cname in enumerate(foodb["name"].tolist()):
        if cname in name_to_fdb_idx:
            raise ValueError(f"Duplicate compound name in FoodDB.csv: {cname}")
        name_to_fdb_idx[cname] = idx

    # Parse FlavorDB2 cluster assignments
    food_to_cat = parse_flavordb_clusters(clusters_txt)
    assert len(food_to_cat) == 683, f"Expected 683 FlavorDB2 foods, got {len(food_to_cat)}"

    # Stream presence CSV into CSR matrix (fast & exact CSV quoting support)
    logger.info("Loading binary presence matrix from %s...", presence_csv.name)
    raw_food_names: list[str] = []
    norm_food_names: list[str] = []
    indptr: list[int] = [0]
    indices: list[int] = []

    with open(presence_csv, "r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter=";")
        header = next(reader)
        assert header[0] == "food_name", f"Unexpected first column: {header[0]}"
        pres_compound_names = header[1:]
        n_pres_cols = len(pres_compound_names)

        for row in reader:
            if not row:
                continue
            fname_raw = row[0]
            fname_norm = normalize_food_name(fname_raw)
            raw_food_names.append(fname_raw)
            norm_food_names.append(fname_norm)
            for col_idx, val in enumerate(row[1:]):
                if val == "1":
                    indices.append(col_idx)
            indptr.append(len(indices))

    n_foods = len(norm_food_names)
    assert n_foods == 683, f"Expected 683 foods in presence CSV, got {n_foods}"
    assert len(set(norm_food_names)) == 683, "Duplicate normalized food names in presence CSV"
    assert set(norm_food_names) == set(food_to_cat.keys()), (
        f"Food mismatch between presence CSV and FlavorDB2 clusters: "
        f"only_in_pres={set(norm_food_names) - set(food_to_cat.keys())}, "
        f"only_in_clusters={set(food_to_cat.keys()) - set(norm_food_names)}"
    )

    data = np.ones(len(indices), dtype=np.float32)
    full_csr = sparse.csr_matrix(
        (data, np.asarray(indices, dtype=np.int32), np.asarray(indptr, dtype=np.int32)),
        shape=(n_foods, n_pres_cols),
        dtype=np.float32,
    )

    # Sort foods canonically by normalized food_id
    food_order = np.argsort(norm_food_names)
    food_ids = [norm_food_names[i] for i in food_order]
    food_names_raw = [raw_food_names[i] for i in food_order]
    full_csr = full_csr[food_order].tocsr()

    # Filter strictly to active compounds (appearing in >= 1 of the 683 foods)
    col_nnz = np.asarray(full_csr.sum(axis=0)).ravel()
    active_col_idx = np.flatnonzero(col_nnz > 0)
    assert len(active_col_idx) == 55747, (
        f"Expected 55,747 active compounds in 683 foods, got {len(active_col_idx)}"
    )

    presence_csr = full_csr[:, active_col_idx].tocsr()
    presence_csr.sort_indices()

    # Align compound metadata & taste probabilities
    active_names = [pres_compound_names[c] for c in active_col_idx]
    fdb_indices = []
    for cname in active_names:
        if cname not in name_to_fdb_idx:
            raise KeyError(f"Active compound missing in FoodDB.csv: {cname}")
        fdb_indices.append(name_to_fdb_idx[cname])
    fdb_idx_arr = np.asarray(fdb_indices, dtype=np.int64)

    compound_ids = foodb["public_id"].iloc[fdb_idx_arr].tolist()
    parent_smiles = foodb["Parent_SMILES"].iloc[fdb_idx_arr].tolist()
    taste_probs = probs_all[fdb_idx_arr].copy()

    # Verify active compound SMILES & taste probs
    assert all(bool(s and s.strip()) for s in parent_smiles), "Found empty Parent_SMILES"
    assert np.allclose(taste_probs.sum(axis=1), 1.0, atol=1e-5), "Active taste_probs do not sum to 1"

    # Build aligned ground-truth labels
    categories = [food_to_cat[fid] for fid in food_ids]
    label_names = sorted(set(categories))
    assert len(label_names) == 30, f"Expected 30 FlavorDB2 categories, got {len(label_names)}"
    cat_to_id = {c: i for i, c in enumerate(label_names)}
    y_true = np.asarray([cat_to_id[c] for c in categories], dtype=np.int64)

    food_compounds = [
        presence_csr.indices[presence_csr.indptr[r] : presence_csr.indptr[r + 1]].astype(np.int32)
        for r in range(n_foods)
    ]
    assert all(len(fc) >= 1 for fc in food_compounds), "Found food with 0 compounds!"

    logger.info(
        "Loaded FoodDataset: N=%d foods, V=%d active compounds, %d classes, "
        "median |C(f)|=%.1f, taste means (active)=%s",
        n_foods,
        len(compound_ids),
        len(label_names),
        float(np.median([len(fc) for fc in food_compounds])),
        dict(zip(TASTE_NAMES, np.round(taste_probs.mean(axis=0), 4).tolist())),
    )

    return FoodDataset(
        food_ids=food_ids,
        food_names_raw=food_names_raw,
        categories=categories,
        label_names=label_names,
        y_true=y_true,
        compound_ids=compound_ids,
        compound_names=active_names,
        parent_smiles=parent_smiles,
        taste_probs=taste_probs,
        presence_csr=presence_csr,
        food_compounds=food_compounds,
    )


if __name__ == "__main__":
    from food_embeddings.utils import setup_logging

    setup_logging()
    ds = load_dataset()
    print(f"Verified dataset: {ds.n_foods} foods x {ds.n_compounds} compounds, {ds.n_classes} classes")
    print(f"Cupuacu present: {'Cupuacu' in ds.food_ids}, Dragee present: {'Dragee' in ds.food_ids}")
    print(f"Taste prob means (active): {dict(zip(TASTE_NAMES, ds.taste_probs.mean(axis=0)))}")
