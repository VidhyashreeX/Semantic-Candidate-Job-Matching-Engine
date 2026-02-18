# Semantic Candidate-Job Matching Engine

Python backend service that performs **semantic** candidate-job matching using sentence embeddings and manual cosine similarity.

## Tech Stack

- Python 3.10+
- FastAPI (API layer)
- SentenceTransformers (`all-MiniLM-L6-v2`) for embeddings
- FAISS (vector index storage)
- NumPy (manual cosine similarity)
- Pydantic (request/response validation)

## Project Structure

```text
app/
  api/
    routes/
      candidates.py
      jobs.py
  db/
    vector_store.py
  models/
    entities.py
  schemas/
    candidate.py
    job.py
    match.py
  services/
    embedding_service.py
    matching_service.py
  main.py
postman/
  Semantic-Candidate-Job-Matching-Engine.postman_collection.json
Dockerfile
requirements.txt
README.md
```

## API Endpoints

- `POST /candidates`
  - Creates a candidate profile.
  - Generates embedding from `skill_description`.
  - Stores vector in FAISS and metadata in memory.

- `POST /jobs`
  - Creates a job posting.
  - Generates embedding from job `description`.
  - Stores vector in FAISS and metadata in memory.

- `GET /jobs/{job_id}/match`
  - Retrieves target job embedding.
  - Compares job embedding with every candidate embedding.
  - Computes similarity using manual cosine formula.
  - Returns top 5 matches sorted by:
    1. Similarity score (descending)
    2. Experience (descending, tie-breaker)

## Similarity Metric (Manual)

Cosine similarity is implemented manually in `app/services/matching_service.py`:

```text
cos(theta) = (A · B) / (||A|| * ||B||)
```

Where:
- `A` = job embedding
- `B` = candidate embedding

Implementation details:
- Dot product: `np.dot(A, B)`
- Vector norms: `np.linalg.norm(A)`, `np.linalg.norm(B)`
- Zero-norm safeguard returns `0.0`

## Why This Is Semantic Matching

The embedding model maps text to dense vectors representing meaning, so related concepts can match even if wording differs.

Example:
- Candidate: `ICU nurse with German A2 certification`
- Job: `ICU nurse in Germany with basic German`

These should score high due to semantic similarity.

Unrelated profile example:
- Candidate: `Industrial electrician for high-voltage systems`

This should score low for the ICU nursing role.

## Setup

1. Create virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run server:

```bash
uvicorn app.main:app --reload
```

3. Open docs:

- Swagger UI: `http://127.0.0.1:8000/docs`

## Sample Requests

### Create candidate

```bash
curl -X POST 'http://127.0.0.1:8000/candidates' \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "Anika Sharma",
    "skill_description": "ICU nurse with German A2 certification and 5 years emergency care",
    "experience": 5,
    "location": "India"
  }'
```

### Create job

```bash
curl -X POST 'http://127.0.0.1:8000/jobs' \
  -H 'Content-Type: application/json' \
  -d '{
    "title": "Critical Care Nurse",
    "country": "Germany",
    "description": "Looking for ICU nurse in Germany with basic German communication skills"
  }'
```

## Demo Recording

A demo recording of the Semantic Candidate-Job Matching Engine in action is available at:

https://drive.google.com/drive/folders/1FD1GUwVIAFM_C1-pXqt3b1VAeP9rtKzW?usp=sharing

This folder contains public access links to view the demo and understand how the semantic matching works in practice.

