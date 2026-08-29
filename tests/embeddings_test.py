from unittest.mock import patch
import numpy as np
from embeddings import get_or_compute_embedding

def test_cache_hit_skips_inference(monkeypatch):
    monkeypatch.setattr("embeddings.load_cached", lambda path: np.array([1.0, 2.0]))
    with patch("embeddings.embed") as mock_embed:
        get_or_compute_embedding("fake.wav")
        mock_embed.assert_not_called()