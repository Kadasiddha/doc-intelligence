# Document Intelligence API

[![CI](https://github.com/Kadasiddha/doc-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/Kadasiddha/doc-intelligence/actions/workflows/ci.yml)

An end-to-end Intelligent Document Processing (IDP) backend. It takes PDFs,
scans, images and Excel files; extracts markdown and validated structured
tables; and serves hybrid search and grounded, cited Q&A over the results.
It runs locally by default: Postgres + pgvector, Redis/Celery workers,
PaddleOCR, and a local LLM through Ollama. No document leaves the host
unless you configure a remote OCR service.

**Stack:** Python · FastAPI · PostgreSQL + pgvector · SQLAlchemy · Celery + Redis ·
PaddleOCR + img2table · pypdfium2 · Ollama (`qwen2.5:7b-instruct`, `nomic-embed-text`) ·
optional Unlimited-OCR 2 model server · Docker Compose · Streamlit UI

---

## What it does

- **Ingestion:** PDF, JPEG/PNG and `.xlsx` upload, validated by content rather than
  by `Content-Type`; password-protected PDFs supported.
- **Text extraction:** reads the native PDF text layer when present and falls back
  to OCR only for scanned pages. The OCR backend is pluggable: local PaddleOCR by
  default, or Baidu's Unlimited-OCR 2 through a model server included in this repo
  (CUDA / Apple MPS / CPU auto-select) or any compatible SGLang endpoint.
- **Table extraction:** three detection passes (bordered, borderless, and a custom
  pass for horizontal-rule-only tables), then structuring that is checked against
  the source cells before it is stored.
- **Classification:** best-effort document-type classification (invoice, statement,
  contract, ...).
- **Retrieval:** per-page and per-table embeddings; hybrid full-text + vector search
  fused with Reciprocal Rank Fusion (RRF).
- **Grounded Q&A:** `POST /ask` answers questions over chosen documents, with
  citations back to the page or the specific table record.
- **Operations:** durable background jobs with retries, CSV/JSON table export, an
  analytics dashboard, and a Streamlit UI.

## Architecture

```mermaid
flowchart LR
    U[Client / Streamlit UI] -->|upload, poll, ask| API[FastAPI]
    API --> PG[(PostgreSQL + pgvector)]
    API -->|enqueue job| R[(Redis)]
    R --> W[Celery worker]
    W --> PG
    W -->|no text layer| OCR{OCR backend}
    OCR --> P[PaddleOCR local]
    OCR --> UO[Unlimited-OCR server<br/>ocr_host/ or SGLang]
    W -->|table structuring,<br/>classification, embeddings| LLM[Ollama]
    API -->|/ask answer generation| LLM
```

**Pipeline per document**

1. **Upload:** the original file is stored in Postgres.
2. **Pages:** PDFs and images are split into pages and rendered to PNG; Excel
   sheets are converted straight to markdown.
3. **Markdown** (async job): native text via `pypdfium2`; for scanned pages,
   OCR (batched when using Unlimited-OCR). Each page is embedded as soon as it finishes.
4. **Tables** (async job): detection → key/value fast path, or LLM structuring →
   validation → raw-rows fallback flagged `needs_review`. Then document
   classification.
5. **Serve:** search across the corpus, cited chat, export, analytics.

Jobs are Celery tasks backed by Redis: they survive API/worker restarts, retry up
to twice, and report progress through `process_stage` on the document.

## Design decisions and trade-offs

| Decision | Why |
|---|---|
| **Native text first, OCR only as a fallback** | Born-digital PDFs make up most enterprise input. Reading the text layer gives zero OCR misreads and needs no GPU. OCR cost is only paid for pages that are actually scanned. |
| **`pypdfium2` (Apache-2.0) instead of PyMuPDF (AGPL-3.0)** | AGPL would require open-sourcing a hosted SaaS product or buying a commercial license. The licensing risk was removed at the dependency level. |
| **Validate LLM table output against the source cells** | Every original cell value must appear in the structured output. If one is missing, the raw rows are stored and the document is flagged `needs_review`. Losing a number silently is worse than showing less structured output. |
| **Deterministic path for key/value tables** | Two-column layouts are parsed without an LLM call: faster, cheaper, and with no hallucination risk. |
| **Hybrid retrieval with RRF over pages *and* tables** | Full-text search catches exact identifiers (invoice numbers, clause IDs); vectors catch paraphrases. Fusing four ranked lists avoids hand-tuning score weights. |
| **Small non-reasoning model for grounded Q&A** | Measured on the dev machine: about 30 s per answer with `qwen2.5:7b-instruct` versus 17+ min with a vision/"thinking" model on the same question and excerpts. Retrieval-grounded answers don't benefit from chain-of-thought. |
| **Pluggable OCR backend** | The default runs anywhere on CPU. A higher-quality model server is optional: run it in-repo or point at a hosted SGLang endpoint. When it isn't configured, PaddleOCR is used. |
| **Durable job queue (Celery + Redis)** | Table extraction can take minutes per page. Jobs must not depend on an HTTP request or one process staying alive. |

## Quick start

```bash
cp .env.example .env
ollama serve            # Ollama runs natively on the host, so it keeps GPU/Metal acceleration
docker compose up --build
```

API and Swagger UI: `http://127.0.0.1:8000/docs`. Dashboard: `http://127.0.0.1:8000/dashboard`.

For manual (non-Docker) setup, the Streamlit UI, the optional Unlimited-OCR
server, and the known PaddleOCR-in-Docker issue on Apple Silicon, see
**[docs/SETUP.md](docs/SETUP.md)**.

## API overview

| Method & path | Purpose |
|---|---|
| `POST /documents` | Upload a document |
| `POST /documents/{id}/pages` | Split into pages / sheets |
| `POST /documents/{id}/markdown` | Async markdown extraction (202) |
| `POST /documents/{id}/tables` | Async table extraction + classification (202) |
| `GET /documents`, `GET /documents/{id}` | List / poll status |
| `GET /documents/{id}/pages`, `.../pages/{n}/image` | Page markdown and images |
| `GET /documents/{id}/tables`, `.../tables/export?format=csv\|json` | Structured tables |
| `GET /search?q=...` | Hybrid search across all documents |
| `POST /ask` | Grounded, cited Q&A over selected documents |
| `GET /analytics/summary`, `GET /dashboard` | Analytics |

Request/response details, status codes and throughput notes:
**[docs/API.md](docs/API.md)**.

## Project structure

```text
doc-intelligence/
├── app/
│   ├── main.py           # FastAPI app and routes
│   ├── Configuration/    # Database engine and session
│   ├── DBModels/         # Document, Page, PageTable (SQLAlchemy)
│   ├── Prompts/          # Classification, table-structuring, grounded-QA prompts
│   ├── Services/         # Pipeline: pages, OCR, tables, search, Celery jobs
│   └── static/           # Dashboard
├── ocr_host/             # Optional Unlimited-OCR model server (+ tests)
├── ui/                   # Streamlit client
├── tests/                # Unit tests
├── docs/                 # Setup and API reference
├── Dockerfile
└── docker-compose.yml    # db, redis, app, worker, model-init, optional unlimited-ocr
```

## Tests

```bash
pytest tests ocr_host/tests
```

## Known limitations

- **PaddleOCR on Apple Silicon Docker:** PaddleOCR segfaults inside Docker on
  Apple Silicon (upstream bug
  [PaddlePaddle/Paddle#76111](https://github.com/PaddlePaddle/Paddle/issues/76111)).
  Run the app natively for table extraction on that platform.
- **Ruled-text table pass:** it assumes left-aligned columns and visible row
  padding, and has been validated on constructed fixtures rather than a broad
  corpus.
- **Single-tenant:** there is no authentication, and the schema is created at
  startup (`create_all`) rather than through migrations.

## Roadmap to production

- Alembic migrations; API-key/JWT auth; tenant isolation (`tenant_id` on all records)
- LLM provider interface (Ollama / hosted APIs) behind one contract
- Evaluation harness: OCR character error rate, table-extraction F1, and RAG
  faithfulness on a labeled set
- Observability: structured logs, Prometheus metrics, OpenTelemetry traces across API → worker → model calls
- Kubernetes/Helm deployment with queue-depth-based worker autoscaling

## License

[MIT](LICENSE)
