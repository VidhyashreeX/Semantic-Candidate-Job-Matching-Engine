from __future__ import annotations

from fastapi import APIRouter

from app.db.vector_store import vector_store
from app.schemas.candidate import CandidateCreateRequest, CandidateResponse
from app.services.runtime import embedding_service


router = APIRouter(prefix="/candidates", tags=["candidates"])


@router.post("", response_model=CandidateResponse)
def create_candidate(payload: CandidateCreateRequest) -> CandidateResponse:
    embedding = embedding_service.encode_text(payload.skill_description)
    created = vector_store.add_candidate(
        name=payload.name,
        skill_description=payload.skill_description,
        experience=payload.experience,
        location=payload.location,
        embedding_vector=embedding,
    )

    return CandidateResponse(
        id=created.id,
        name=created.name,
        skill_description=created.skill_description,
        experience=created.experience,
        location=created.location,
        created_at=created.created_at,
    )
