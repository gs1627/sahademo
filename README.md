# SAHA Resource Hub — Backend

Local-first educational resource management, hybrid retrieval, and grounded textbook Q&A backend built with FastAPI, SQLite, PyMuPDF, FastEmbed, local Qdrant, and Ollama.

---

## 1. Project Architecture

```text
PDF Upload ──► Validation ──► PyMuPDF Text Extraction & Normalization
                                        │
                                        ▼
                            Page-Aware Text Chunking
                                        │
                                        ▼
                            Structural Content Analysis (v1.2)
                                        │
                                        ▼
                       Local FastEmbed (BAAI/bge-small-en-v1.5, 384-d)
                                        │
                                        ▼
                       Local Persistent Qdrant (saha_resource_chunks)
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
  Hybrid Search (/api/v1/search/)                       Grounded Answers (/api/v1/answer/)
  (Qdrant Cosine + BM25 + Weighted RRF                  (Intent-aware prompt + Ollama Mistral
   + Intent & Feature-Aware Ranking)                     + Source Marker Citation Validation)
```

### Backend Module Layout

```text
backend/
├── main.py                       # FastAPI app, lifespan DB init, / and /health endpoints
├── config.py                     # Pydantic settings and local storage directory setup
├── database.py                   # SQLAlchemy engine (SQLite busy_timeout) and session dependency
├── models.py                     # SQLAlchemy Resource ORM model
├── api/
│   ├── resources.py              # Upload, list, metadata, and download routes
│   ├── processing.py             # PDF validation and text extraction route
│   ├── chunking.py               # Page-aware chunking and chunk retrieval routes
│   ├── ingestion.py              # /embed, /index, and full sequential /ingest routes
│   ├── search.py                 # Hybrid semantic + keyword search route
│   └── answers.py                # Grounded Q&A route
└── services/
    ├── storage_utils.py          # Resource ID validation, path safety, atomic JSON writes, locks
    ├── vector_store.py           # Process-safe local Qdrant session & collection constants
    ├── pdf_processor.py          # PDF validation, PyMuPDF extraction, text normalization
    ├── content_analysis.py       # Passage structural/formula/derivation feature detection (v1.2)
    ├── chunking.py               # Page-aware character window chunker (1000 chars, 150 overlap)
    ├── embedding.py              # Cached local FastEmbed model & vector validation
    ├── indexing.py               # Batch Qdrant upserts, deterministic UUID5 IDs, stale cleanup
    ├── semantic_search.py        # Hybrid Qdrant + BM25 + RRF + intent & feature-aware ranking
    └── answer_generation.py      # Intent-aware grounded prompt, Ollama client, citation check
```

---

## 2. Technology Stack

- **API Framework:** FastAPI, Uvicorn, Pydantic v2
- **Database:** SQLite + SQLAlchemy
- **PDF Processing:** PyMuPDF (`pymupdf`)
- **Embeddings:** FastEmbed (`BAAI/bge-small-en-v1.5`, 384-dimensional vectors)
- **Vector Database:** Local persistent Qdrant (`qdrant-client`, collection `saha_resource_chunks`, Cosine distance)
- **Local LLM:** Ollama (`mistral:latest` by default)

---

## 3. Installation & Environment Setup

### Prerequisites
- Python 3.12+ (`numpy==2.5.5` requires `>=3.12`; developed and verified on Python 3.13)
- [Ollama](https://ollama.com/) installed locally for answer generation

### Virtual Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` is UTF-8 encoded and pins all direct runtime and test dependencies (including `fastembed`, `qdrant-client`, and `httpx`).

### Environment Variables (`.env`)

All settings are loaded through Pydantic `Settings` in `backend/config.py`:

```env
APP_NAME=SAHA Resource Hub
APP_VERSION=0.1.0
DEBUG=True

# Ollama configuration
OLLAMA_URL=http://127.0.0.1:11434
OLLAMA_MODEL=mistral:latest
OLLAMA_TIMEOUT=90

# CORS allowed origins (comma-separated or JSON array; wildcard "*" is rejected)
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173
# Optional extra deployed frontend origin (e.g. https://saha.example.com)
FRONTEND_ORIGIN=
```

### CORS Configuration

- Local Vite development origins (`http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, `http://127.0.0.1:4173`) are allowed by default.
- For a deployed frontend, set `FRONTEND_ORIGIN=https://your-frontend.example.com` or override `CORS_ORIGINS` with an explicit comma-separated list or JSON array of origins.
- Wildcard `*` origins are stripped so credentialed CORS never falls back to unrestricted wildcard access.

---

## 4. Ollama Setup

1. Install Ollama for Windows.
2. Pull the Mistral model:
   ```powershell
   ollama pull mistral:latest
   ```
3. Ensure the Ollama service is running (`http://127.0.0.1:11434`):
   ```powershell
   ollama serve
   ```

> If Ollama is not running or unreachable, `/api/v1/answer/` returns HTTP `503` cleanly without crashing the server, while upload, ingestion, and `/api/v1/search/` continue working normally.

---

## 5. Starting the Backend

Run from the project root (`SAHA-RESOURCE-HUB`):

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Interactive Swagger docs will be available at `http://127.0.0.1:8000/docs`.

---

## 6. API Endpoint Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Basic service status |
| `GET` | `/health` | Liveness & live SQLite connectivity check (`200` / `503`) |
| `GET` | `/ready` | Dependency readiness check reporting SQLite, local Qdrant, and separate Ollama `server_status` + `model_status` (`200` ready/degraded, `503` unavailable) |
| `POST` | `/api/v1/resources/` | Upload a PDF (`.pdf`, valid `%PDF-` header, max 25 MB) |
| `GET` | `/api/v1/resources/` | List uploaded resources (`skip`, `limit` pagination) |
| `GET` | `/api/v1/resources/{resource_id}` | Get metadata for a resource |
| `GET` | `/api/v1/resources/{resource_id}/download` | Download the original stored PDF |
| `POST` | `/api/v1/resources/{resource_id}/process` | Extract and normalize PDF text (`{id}.json`) |
| `POST` | `/api/v1/resources/{resource_id}/chunk` | Create page-aware chunks & features (`{id}_chunks.json`) |
| `GET` | `/api/v1/resources/{resource_id}/chunks` | Retrieve generated chunks JSON |
| `POST` | `/api/v1/resources/{resource_id}/embed` | Generate 384-d FastEmbed vectors (`{id}_embeddings.json`) |
| `POST` | `/api/v1/resources/{resource_id}/index` | Batch upsert vectors into Qdrant & prune stale points |
| `POST` | `/api/v1/resources/{resource_id}/ingest` | Run full sequential pipeline (extract → chunk → embed → index) |
| `POST` | `/api/v1/search/` | Hybrid semantic + BM25 search across all or one `resource_id` |
| `POST` | `/api/v1/answer/` | Retrieve passages and generate a cited Ollama answer |

---

## 7. Upload & Ingestion Workflow

### Option A: One-Step Full Ingestion (Recommended)

1. **Upload PDF:**
   ```powershell
   curl.exe -X POST http://127.0.0.1:8000/api/v1/resources/ -F "file=@path\to\textbook.pdf"
   ```
2. **Run full ingestion using the returned `resource.id`:**
   ```powershell
   curl.exe -X POST http://127.0.0.1:8000/api/v1/resources/<resource_id>/ingest
   ```

The `/ingest` endpoint executes all stages sequentially under a per-resource lock:
1. Verifies DB ownership and resolves the PDF safely.
2. Validates and extracts text per page (`{id}.json`).
3. Generates page-aware chunks and structural content features (`{id}_chunks.json`).
4. Generates 384-d embeddings (`{id}_embeddings.json`).
5. Upserts vectors into Qdrant (`saha_resource_chunks`) with deterministic UUID5 point IDs (`uuid5(NAMESPACE_URL, chunk_id)`), removes any stale points belonging only to `<resource_id>`, and returns a structured report.

### Option B: Step-by-Step Pipeline

You can also invoke each stage individually in order:
`POST /process` → `POST /chunk` → `POST /embed` → `POST /index`.

---

## 8. Search & Answer Examples

### Hybrid Search (`POST /api/v1/search/`)

```json
{
  "query": "What is the formula for electrical power using current and resistance?",
  "top_k": 5,
  "resource_id": "52db34dc-13bf-4966-a6e4-1926eceb3f64"
}
```

### Grounded Answer (`POST /api/v1/answer/`)

```json
{
  "query": "Explain the difference between resistance and resistivity.",
  "top_k": 5,
  "resource_id": "52db34dc-13bf-4966-a6e4-1926eceb3f64"
}
```

Response fields include `answer`, `grounded`, `citation_validation` (`source_markers_validated_only`, `insufficient_evidence`, `failed`, or `no_passages`), `verification_note`, `evidence_status`, `intent`, `warnings`, and `sources` (with `source_id`, `resource_id`, `chunk_id`, `page_number`, `passage_type`, `retrieval_score`, `excerpt`).

---

## 9. Storage Structure

```text
saha.db                              # SQLite resource metadata database
storage/
├── originals/
│   └── <resource_id>.pdf            # Uploaded original PDFs
├── processed/
│   ├── <resource_id>.json           # Extracted & normalized page text
│   ├── <resource_id>_chunks.json    # Page-aware chunks & content_features
│   └── <resource_id>_embeddings.json# 384-d FastEmbed vectors
├── vector_db/
│   └── collection/saha_resource_chunks/storage.sqlite  # Local persistent Qdrant DB
└── backups/                         # Pre-edit backups
```

---

## 10. Frontend Integration Readiness (v0)

The FastAPI backend and React (Vite) frontend run as independent processes:

- **Local Development:**
  - Backend API base URL: `http://127.0.0.1:8000`
  - Vite frontend dev server (`http://localhost:5173` or `http://127.0.0.1:5173`) is allowed out of the box via default `CORS_ORIGINS`.
- **Deployed / Staging Environment:**
  - Set `FRONTEND_ORIGIN=https://your-deployed-frontend.example.com` (or override `CORS_ORIGINS`) in `.env` on the backend host, and point the frontend's API base URL environment variable (e.g. `VITE_API_BASE_URL`) at the backend URL.
  - Wildcard `*` origins are stripped so credentialed CORS never permits unrestricted wildcard access.

### Endpoints Ready for Immediate Frontend Use

- **System status:** `GET /health` (liveness + SQLite) and `GET /ready` (checks SQLite, Qdrant, Ollama `server_status`, and `model_status`; `capabilities.answer_generation` is `false` whenever the server is down or `OLLAMA_MODEL` is missing).
- **Resource management:** `POST /api/v1/resources/` (multipart PDF upload), `GET /api/v1/resources/`, `GET /api/v1/resources/{resource_id}`, `GET /api/v1/resources/{resource_id}/download`.
- **Ingestion:** `POST /api/v1/resources/{resource_id}/ingest` (single-call extraction, chunking, embedding, and Qdrant indexing).
- **Retrieval & Q&A:** `POST /api/v1/search/` and `POST /api/v1/answer/`.

---

## 11. Testing Instructions

### Isolated Automated Backend Tests (Clean-Clone Reproducible)

Run the full isolated test suite (uses temporary SQLite & Qdrant directories and self-contained fixture PDFs; never modifies user data and runs on a clean GitHub clone):

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_backend_comprehensive -v
```

### Optional Live Ollama Smoke Test

Run independently of Qdrant/SQLite to verify live Ollama generation using `OLLAMA_URL` and `OLLAMA_MODEL` (skips automatically if Ollama or the configured model is unavailable):

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_ollama_smoke -v
```

---

## 12. Known Limitations

- **Single-process Qdrant local storage:** Local persistent Qdrant uses an exclusive file lock (`storage/vector_db/.lock`). Run Uvicorn with a single worker (`--workers 1`, the default) and do not run external scripts against `storage/vector_db` while the API server is running.
- **In-memory BM25 corpus scanning:** `semantic_search` scrolls matching chunk payloads from Qdrant and computes BM25 scores in Python (`O(N)` in corpus/resource chunk count; tokenization is cached with `@lru_cache`). This works well for single textbooks/thousands of chunks, while larger multi-textbook deployments should move lexical scoring to SQLite FTS5 or Qdrant sparse vectors.
- **Synchronous ingestion requests:** `POST /api/v1/resources/{resource_id}/ingest` executes extraction, chunking, embedding, and indexing synchronously within the HTTP request (with per-resource locking and early DB session release). Very large PDFs can keep the request open for tens of seconds.
- **No OCR for scanned PDFs:** PDFs containing only scanned images without an embedded text layer will return HTTP `422` during chunking/ingestion.
- **Citation validation scope:** `citation_validation: "source_markers_validated_only"` verifies that `[S#]` markers in the LLM output match retrieved passage IDs; it does not independently verify mathematical or factual correctness beyond the LLM's adherence to the prompt.
- **CPU LLM latency:** Running `mistral:latest` on a laptop CPU can take tens of seconds per `/api/v1/answer/` call; adjust `OLLAMA_TIMEOUT` if needed.
- **Legacy glyph handling:** Some older PDFs with custom Symbol font encodings may contain Private Use Area characters (`[UNRESOLVED_MATH_GLYPH]`) unless explicitly mapped.
