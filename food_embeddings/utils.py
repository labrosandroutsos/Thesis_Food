"""Shared utilities: determinism, device detection, canonical paths, and caching."""

from __future__ import annotations

import hashlib
import logging
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np

# Repository & canonical reorganized paths
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FOODB_CSV_PATH = DATA_DIR / "raw" / "foodb" / "FoodDB.csv"
FOODB_PREDICTIONS_PATH = DATA_DIR / "raw" / "foodb" / "FooDB_predictions.txt"
PRESENCE_CSV_PATH = (
    DATA_DIR / "processed" / "presence" / "foodname_compound_presence_0_1_filtered.csv"
)
FLAVORDB_CLUSTERS_PATH = (
    DATA_DIR / "labels" / "flavordb" / "filtered_flavordb_clusters_683.txt"
)

RESULTS_DIR = REPO_ROOT / "results"
CACHE_DIR = RESULTS_DIR / "cache"
EMBEDDINGS_CACHE_DIR = CACHE_DIR / "food_embeddings"
INTERPRETABILITY_DIR = RESULTS_DIR / "interpretability"

TASTE_NAMES = ("bitter", "sweet", "umami", "other")
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure consistent logging across all experiment scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger("food_embeddings")


def ensure_dirs() -> None:
    """Ensure all required output and cache directories exist."""
    for d in (RESULTS_DIR, CACHE_DIR, EMBEDDINGS_CACHE_DIR, INTERPRETABILITY_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def deterministic_hash(obj: object) -> int:
    """Deterministic hash function for Gensim Word2Vec (independent of PYTHONHASHSEED)."""
    digest = hashlib.md5(str(obj).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def get_device(prefer_gpu: bool = True) -> str:
    """Detect best available PyTorch compute device (CUDA -> MPS -> CPU)."""
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalization safe against zero-norm vectors."""
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32)


def save_food_embedding(
    name: str,
    embeddings: np.ndarray,
    food_ids: list[str],
    meta: Optional[dict] = None,
) -> Path:
    """Save aligned food embedding matrix and food_ids to results/cache/food_embeddings/."""
    ensure_dirs()
    out_path = EMBEDDINGS_CACHE_DIR / f"{name}.npz"
    payload = {
        "embeddings": np.asarray(embeddings, dtype=np.float32),
        "food_ids": np.asarray(food_ids, dtype=object),
    }
    if meta:
        for k, v in meta.items():
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(out_path, **payload)
    return out_path


def load_food_embedding(name: str) -> tuple[np.ndarray, list[str]]:
    """Load cached food embedding matrix and verify food_ids."""
    path = EMBEDDINGS_CACHE_DIR / f"{name}.npz"
    data = np.load(path, allow_pickle=True)
    return data["embeddings"].astype(np.float32), [str(x) for x in data["food_ids"].tolist()]
