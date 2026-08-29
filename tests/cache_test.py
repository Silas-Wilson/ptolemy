import numpy as np
from cache import save_cache, load_cached

def test_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr("cache.CACHE_DIR", tmp_path)
    original = np.random.rand(512).astype(np.float32)

    save_cache("/fake/path.wav", original)
    loaded = load_cached("/fake/path.wav")

    np.testing.assert_array_equal(loaded, original)