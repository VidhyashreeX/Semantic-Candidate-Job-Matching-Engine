from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class CandidateCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    skill_description: str = Field(min_length=1)
    experience: float = Field(ge=0)
    location: str = Field(min_length=1, max_length=200)


class CandidateResponse(BaseModel):
    id: UUID
    name: str
    skill_description: str
    experience: float
    location: str
    created_at: datetime
