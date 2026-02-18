from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

import faiss
import numpy as np

from app.models.entities import CandidateEntity, JobEntity


class VectorStore:
    """In-memory metadata + FAISS indexes for embeddings."""

    def __init__(self) -> None:
        self._embedding_dim: int | None = None
        self._candidate_index: faiss.IndexIDMap2 | None = None
        self._job_index: faiss.IndexIDMap2 | None = None

        self._candidate_meta: dict[UUID, CandidateEntity] = {}
        self._job_meta: dict[UUID, JobEntity] = {}

        self._next_candidate_faiss_id = 1
        self._next_job_faiss_id = 1

    def _ensure_indexes(self, embedding_dim: int) -> None:
        if self._embedding_dim is None:
            self._embedding_dim = embedding_dim
            self._candidate_index = faiss.IndexIDMap2(faiss.IndexFlatL2(embedding_dim))
            self._job_index = faiss.IndexIDMap2(faiss.IndexFlatL2(embedding_dim))
            return

        if self._embedding_dim != embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self._embedding_dim}, got {embedding_dim}"
            )

    def add_candidate(
        self,
        name: str,
        skill_description: str,
        experience: float,
        location: str,
        embedding_vector: np.ndarray,
    ) -> CandidateEntity:
        self._ensure_indexes(embedding_vector.shape[0])

        candidate_id = uuid4()
        faiss_id = self._next_candidate_faiss_id
        self._next_candidate_faiss_id += 1

        entity = CandidateEntity(
            id=candidate_id,
            name=name,
            skill_description=skill_description,
            experience=experience,
            location=location,
            embedding_vector=embedding_vector,
            created_at=datetime.now(timezone.utc),
            faiss_id=faiss_id,
        )

        assert self._candidate_index is not None
        self._candidate_index.add_with_ids(
            embedding_vector.reshape(1, -1), np.array([faiss_id], dtype=np.int64)
        )

        self._candidate_meta[candidate_id] = entity
        return entity

    def add_job(
        self,
        title: str,
        country: str,
        description: str,
        embedding_vector: np.ndarray,
    ) -> JobEntity:
        self._ensure_indexes(embedding_vector.shape[0])

        job_id = uuid4()
        faiss_id = self._next_job_faiss_id
        self._next_job_faiss_id += 1

        entity = JobEntity(
            id=job_id,
            title=title,
            country=country,
            description=description,
            embedding_vector=embedding_vector,
            created_at=datetime.now(timezone.utc),
            faiss_id=faiss_id,
        )

        assert self._job_index is not None
        self._job_index.add_with_ids(
            embedding_vector.reshape(1, -1), np.array([faiss_id], dtype=np.int64)
        )

        self._job_meta[job_id] = entity
        return entity

    def get_job(self, job_id: UUID) -> JobEntity | None:
        return self._job_meta.get(job_id)

    def list_candidates(self) -> list[CandidateEntity]:
        return list(self._candidate_meta.values())


vector_store = VectorStore()
