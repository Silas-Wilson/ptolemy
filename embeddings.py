from transformers import ClapModel, ClapProcessor
import librosa
import torch
import umap
import numpy as np
from cache import load_cached, save_cache

SAMPLE_RATE = 48000
COORDINATE_SCALE = 100

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = None
processor = None

def _ensure_model_loaded():
    global model, processor
    if model is None:
        model = ClapModel.from_pretrained("laion/clap-htsat-unfused").to(device)
        processor = ClapProcessor.from_pretrained("laion/clap-htsat-unfused")

def unload_model():
    global model, processor
    model = None
    processor = None
    if device == "cuda":
        torch.cuda.empty_cache()

def get_or_compute_embedding(path: str) -> np.ndarray | None:
    cached = load_cached(path)
    if cached is not None:
        return cached

    embedding = embed(path)
    if embedding is not None:
        save_cache(path, embedding)
    return embedding

def embed(path: str) -> np.ndarray | None:
    _ensure_model_loaded()
    try:
        audio, _ = librosa.load(path, sr=SAMPLE_RATE)
    except Exception as e:
        print(f"Skipping {path}: {e}")
        return None

    if len(audio) == 0:
        print(f"Skipping {path}: empty audio")
        return None


    inputs = processor(audio=audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(device)
    audio_features = model.get_audio_features(**inputs)
    if hasattr(audio_features, "pooler_output"):
        audio_features = audio_features.pooler_output

    return audio_features.detach().cpu().numpy().squeeze()

def get_coordinates(embeddings: np.ndarray) -> np.ndarray:
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)
    coords_2d = reducer.fit_transform(embeddings)
    return coords_2d * COORDINATE_SCALE

