import hashlib
import numpy as np
from pathlib import Path

CACHE_DIR = Path("cache/embeddings")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _cache_path(path: str) -> Path:
    key = hashlib.sha256(path.encode()).hexdigest()
    return CACHE_DIR / f"{key}.npy"

def load_cached(path: str):
    cache_file = _cache_path(path)
    return np.load(cache_file) if cache_file.exists() else None

def save_cache(path: str, embedding: np.ndarray):
    np.save(_cache_path(path), embedding)