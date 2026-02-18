from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.db.vector_store import vector_store
from app.schemas.job import JobCreateRequest, JobResponse
from app.schemas.match import CandidateMatchResult, JobMatchResponse
from app.services.matching_service import rank_candidates
from app.services.runtime import embedding_service


router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("", response_model=JobResponse)
def create_job(payload: JobCreateRequest) -> JobResponse:
    embedding = embedding_service.encode_text(payload.description)
    created = vector_store.add_job(
        title=payload.title,
        country=payload.country,
        description=payload.description,
        embedding_vector=embedding,
    )

    return JobResponse(
        id=created.id,
        title=created.title,
        country=created.country,
        description=created.description,
        created_at=created.created_at,
    )


@router.get("/{job_id}/match", response_model=JobMatchResponse)
def match_candidates_for_job(job_id: UUID) -> JobMatchResponse:
    job = vector_store.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    candidates = vector_store.list_candidates()
    ranked = rank_candidates(job.embedding_vector, candidates, top_k=5)

    return JobMatchResponse(
        job_id=job.id,
        matches=[
            CandidateMatchResult(
                candidate_id=candidate.id,
                similarity_score=score,
                experience=candidate.experience,
            )
            for candidate, score in ranked
        ],
    )
