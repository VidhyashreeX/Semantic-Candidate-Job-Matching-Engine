from __future__ import annotations

from fastapi import FastAPI

from app.api.routes.candidates import router as candidates_router
from app.api.routes.jobs import router as jobs_router


app = FastAPI(
    title="Semantic Candidate-Job Matching Engine",
    version="1.0.0",
    description="Semantic matching service using SentenceTransformers + FAISS + manual cosine similarity.",
)


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok"}


app.include_router(candidates_router)
app.include_router(jobs_router)
