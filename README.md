# Egyptian Legal Advisor

Ask legal questions in Egyptian Arabic and get answers **only from official Egyptian law texts**, each with the exact
article, the source text and a confidence level. React + FastAPI + PostgreSQL/pgvector RAG.

![Answer with article citation](docs/screenshots/answer.png)

## Results (laptop, official Labour Law No. 14 of 2025 as the knowledge base)

| | |
|---|---|
| Ingest | 112-page Official Gazette PDF → 437 searchable chunks, articles 1–298 recognised, ~25 s with local embeddings |
| Answers | usually 2–6 s, structured: summary · confidence · legal basis · sources · notice |
| Grounding | every claim must cite a source; conflicting sources are shown as a conflict; too little evidence → no guess |
| Tests | 54 automated tests |

Official Gazette PDFs store Arabic in "visual" order (presentation-form letters, mirrored brackets, reversed numbers);
`repair_visual_arabic` in `backend/app/services/document_service.py` turns them back into searchable text.

![Sources panel](docs/screenshots/sources.png)

> Prototype for information only; it does not replace a licensed lawyer.

## Current Scope

- One chat page only. No auth, admin pages, or dashboard flows.
- Arabic-first legal answers with required sections and inline citations.
- Uploaded-document RAG on Postgres + pgvector.
- Official-web fallback limited to trusted Egyptian government, court, and regulator domains.
- Mistral and Gemini provider support for chat, embeddings, and vision extraction.
- Vision-based extraction for scanned PDFs and images. No OCR pipeline.

## Implemented Features

- Saved conversations on the same chat page.
- Upload, list, and delete legal documents.
- Automatic legal-branch classification for documents and chunks.
- Optional manual legal-branch override at upload time.
- Branch-aware retrieval for chat queries.
- Heuristic legal metadata extraction for:
  - law number
  - law year
  - article number
  - court name
  - decision number
  - decision date
- Grounded answer generation with citation validation and repair before fallback.
- Evaluation fixtures and scripts for measuring provider answer quality.
- Smoke-test script for the allowlisted official domains.

## Trusted Web Allowlist

Default allowlisted domains:

- `register.cc.gov.eg`
- `cc.gov.eg`
- `sccourt.gov.eg`
- `emj-eg.com`
- `presidency.eg`
- `cabinet.gov.eg`
- `moj.gov.eg`
- `aljaridaofficial.gov.eg`
- `fra.gov.eg`
- `cbe.org.eg`
- `eta.gov.eg`
- `gafi.gov.eg`
- `ntra.gov.eg`
- `edaegypt.gov.eg`

The runtime list is configured by `LEGAL_WEB_ALLOWED_DOMAINS` in `backend/.env.example`.

## Quick Start

1. Start Postgres + pgvector:

```powershell
docker compose up -d
```

2. Create the Conda environment:

```powershell
conda env create -f environment.yml
conda activate legal_advisor_py311
```

3. Copy `backend/.env.example` to `backend/.env` and fill provider keys/models.

4. Apply database migrations:

```powershell
alembic upgrade head
```

5. Install frontend dependencies:

```powershell
Set-Location frontend
npm install
Set-Location ..
```

6. Run the backend:

```powershell
python -m uvicorn app.main:app --reload --app-dir backend
```

7. Run the frontend:

```powershell
Set-Location frontend
npm run dev
```

The bundled pgvector container binds to `127.0.0.1:5433` to avoid conflicts with a local PostgreSQL instance on `5432`.

Default dev URLs:

- frontend: `http://localhost:5173`
- backend: `http://localhost:8000`

## Upload Behavior

The upload drawer supports two modes:

- `تصنيف تلقائي`: the backend classifies the legal branch from the document title and extracted text.
- explicit branch override: the selected branch is stored on the uploaded documents and chunks for that upload batch.

Uploaded files can be `pdf`, `docx`, `txt`, `png`, `jpg`, or `jpeg`.

## Retrieval Behavior

- `hybrid`: search uploaded documents first, then official sites when needed
- `documents`: only uploaded documents
- `web`: only official allowlisted sites

Chat filtering is branch-based, not document-based.

## Useful Commands

Run backend tests:

```powershell
pytest backend/tests -q
```

Compile-check backend modules:

```powershell
python -m compileall backend/app backend/scripts
```

Run the allowlist smoke test:

```powershell
python backend/scripts/smoke_test_allowlist.py
```

Run provider regression evaluation:

```powershell
python backend/scripts/evaluate_chat_quality.py --provider mistral
python backend/scripts/evaluate_chat_quality.py --provider gemini
```
