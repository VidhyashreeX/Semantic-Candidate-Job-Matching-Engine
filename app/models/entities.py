from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

import numpy as np


@dataclass
class CandidateEntity:
    id: UUID
    name: str
    skill_description: str
    experience: float
    location: str
    embedding_vector: np.ndarray
    created_at: datetime
    faiss_id: int


@dataclass
class JobEntity:
    id: UUID
    title: str
    country: str
    description: str
    embedding_vector: np.ndarray
    created_at: datetime
    faiss_id: int
