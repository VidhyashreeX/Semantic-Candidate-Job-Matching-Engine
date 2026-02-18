from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel


class CandidateMatchResult(BaseModel):
    candidate_id: UUID
    similarity_score: float
    experience: float


class JobMatchResponse(BaseModel):
    job_id: UUID
    matches: list[CandidateMatchResult]
