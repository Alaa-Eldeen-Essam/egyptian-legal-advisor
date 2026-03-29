# Egyptian Legal Advisor

Single-page React + FastAPI MVP for Egyptian legal chat with:

- saved conversations on one chat page
- uploaded-document RAG on Postgres + pgvector
- official-web fallback restricted to trusted Egyptian legal domains
- Mistral and Gemini providers
- vision-based extraction for scanned PDFs and images

## Quick Start

1. Start Postgres + pgvector:
   `docker compose up -d`
2. Create the Python env:
   `conda env create -f environment.yml`
3. Copy [backend/.env.example](/D:/Personal/legal_advisor/backend/.env.example) to `backend/.env` and fill provider keys/models.
4. Apply database migrations:
   `alembic upgrade head`
5. Install frontend deps:
   `cd frontend && npm install`
6. Run backend:
   `C:\Users\Alaa_Eldeen\miniconda3\envs\legal_advisor_py311\python.exe -m uvicorn app.main:app --reload --app-dir backend`
7. Run frontend:
   `cd frontend && npm run dev`

The bundled pgvector container binds to `127.0.0.1:5433` to avoid conflicts with any local PostgreSQL instance already using `5432`.
The frontend defaults to `http://localhost:5173` and the backend to `http://localhost:8000` unless overridden.
