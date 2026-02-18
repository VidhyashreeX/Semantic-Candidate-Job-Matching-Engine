from __future__ import annotations

from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingService:
    """Encapsulates model loading and embedding generation."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self._model = SentenceTransformer(model_name)

    def encode_text(self, text: str) -> np.ndarray:
        vector = self._model.encode(text, convert_to_numpy=True)
        return vector.astype(np.float32)
