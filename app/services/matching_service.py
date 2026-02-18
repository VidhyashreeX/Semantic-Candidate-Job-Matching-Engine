from __future__ import annotations

from app.models.entities import CandidateEntity
import numpy as np


def cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """Manual cosine similarity: (A · B) / (||A|| * ||B||)."""

    numerator = float(np.dot(vector_a, vector_b))
    denominator = float(np.linalg.norm(vector_a) * np.linalg.norm(vector_b))

    if denominator == 0.0:
        return 0.0

    return numerator / denominator


def rank_candidates(
    job_embedding: np.ndarray,
    candidates: list[CandidateEntity],
    top_k: int = 5,
) -> list[tuple[CandidateEntity, float]]:
    scored: list[tuple[CandidateEntity, float]] = []

    for candidate in candidates:
        score = cosine_similarity(job_embedding, candidate.embedding_vector)
        scored.append((candidate, score))

    scored.sort(key=lambda item: (item[1], item[0].experience), reverse=True)
    return scored[:top_k]
