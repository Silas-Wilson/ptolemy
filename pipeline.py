import numpy as np

from file_reader import get_paths
from embeddings import get_or_compute_embedding, get_coordinates, unload_model

def run_pipeline(root: str, on_progress) -> list[dict]:
    paths = get_paths(root, "wav")
    total = len(paths)
    embeddings, valid_paths = [], []
    for i, path in enumerate(paths):
        emb = get_or_compute_embedding(path)
        if emb is not None:
            embeddings.append(emb)
            valid_paths.append(path)
        on_progress(i + 1, total)

    unload_model()
    coords = get_coordinates(np.array(embeddings))
    return [{"path": p, "pos": tuple(c)} for p, c in zip(valid_paths, coords)]