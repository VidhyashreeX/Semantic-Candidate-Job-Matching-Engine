from __future__ import annotations

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class JobCreateRequest(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    country: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1)


class JobResponse(BaseModel):
    id: UUID
    title: str
    country: str
    description: str
    created_at: datetime
