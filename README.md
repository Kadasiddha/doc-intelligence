# AI-Document-Intelligence-API

This is an Intelligent Document Processing (IDP) backend project I built to understand how Large Language Models (LLMs) can be used to automate business document workflows.

While working on enterprise applications, I realized that many business processes still depend on manually reading PDF documents and entering required details into other systems. I wanted to understand how this entire pipeline works under the hood, so I built this API from scratch.

Instead of using a ready-made solution, I implemented every major step involved in an IDP pipeline—from PDF/Excel ingestion and page-by-page rendering, through markdown extraction (native PDF text with a local OCR fallback) and structured table extraction, to corpus-wide search and grounded, cited Q&A over the results using a local LLM.

---

# What I've Built

Currently, the project can:

- Upload PDF, image, or Excel documents.
- Store uploaded documents in PostgreSQL.
- Split PDFs/images into individual pages; convert Excel sheets directly to markdown.
- Convert each PDF/image page into a high-resolution PNG image (for display in the UI).
- Extract real markdown from each page — reads a PDF's native text layer directly
  when present (headings, bold, genuine tables, zero OCR misreads), and falls back
  to local PaddleOCR for pages with no text layer by default. Optionally routes
  those pages through the optional project-hosted Unlimited-OCR runtime or a
  compatible separately hosted SGLang service.
- Detect and extract structured tables per page (PaddleOCR + img2table), with a
  deterministic path for key/value layouts, an LLM-assisted path for everything
  else, and a validator that falls back to raw rows — flagged for review — rather
  than ship data the LLM may have dropped or hallucinated.
- Classify each document's type (invoice, statement, contract, ...) using the
  same local LLM, best-effort.
- Compute an embedding per page and per table for hybrid search.
- Read back documents, pages, page images, and extracted tables through the API;
  export a document's tables as CSV or JSON.
- Search across the whole corpus (hybrid full-text + vector, no pre-selected
  sources) for ranked pages/tables with snippets.
- Answer natural-language questions as grounded, cited chat over hand-picked
  sources, using hybrid full-text + vector search fused with Reciprocal Rank
  Fusion (RRF) over both page markdown and extracted table data — the only
  place an LLM is called for text generation.
- Show summary analytics on a small dashboard.

---

# How It Works

Every document follows the same processing flow.

```text
Upload PDF / Image / Excel
      │
      ▼
Store Document
      │
      ▼
Split into Pages (PDF/Image) or Sheets (Excel)
      │
      ▼
Generate High-Resolution PNG Images (PDF/Image only — for display in the UI)
      │
      ▼
Extract Markdown
  ├─ PDF/Image with a native text layer → read text directly (pypdfium2)
  ├─ PDF/Image with no text layer (scanned) → PaddleOCR, or optional Unlimited-OCR service
  └─ Excel → direct conversion (sheet is already structured text)
      │
      ▼
Extract Tables (PDF/Image only — PaddleOCR + img2table, every page)
  ├─ Key/value (2-column) layout → parsed directly, no LLM
  ├─ Everything else → LLM-structured, validated against the source cells
  └─ Validation fails → raw rows stored, flagged needs_review
      │
      ▼
Classify Document Type (best-effort, local LLM)
      │
      ▼
Compute Embeddings (page markdown + table text, for hybrid search)
      │
      ▼
Search the corpus, or ask questions via grounded, cited Chat
(hybrid full-text + vector search, fused with RRF, over both page markdown and
 extracted tables — LLM calls power table structuring, classification and Chat;
 optional Unlimited-OCR inference can also be enabled for scanned pages)
```

---

# Technology Stack

Category	Technology
Language	Python 3
Framework	FastAPI
Database	PostgreSQL
ORM	SQLAlchemy
PDF Processing	pypdfium2 (Apache-2.0 — chosen specifically to avoid pymupdf/pymupdf4llm's AGPL-3.0 licensing)
OCR / Table Detection	PaddleOCR + img2table; optional Unlimited-OCR 2 for markdown
AI Runtime	Ollama
Vector Search	pgvector
Data Format	Markdown + structured JSON

---

# Project Structure

```text
AI-Document-Intelligence-API/
│
├── app/
│   ├── Configuration/    # Database configuration
│   ├── DBModels/         # SQLAlchemy models
│   ├── Prompts/          # Prompt templates
│   ├── Services/         # Business logic
│   ├── static/           # Dashboard HTML
│   └── main.py           # FastAPI application
│
├── ocr_host/             # Optional project-hosted Unlimited-OCR runtime
├── docs/
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── requirements.txt
└── README.md
```

---


# Prerequisites

Before running this project, make sure the following software is installed on your machine.

- Python 3 — 3.12 or 3.13 confirmed working (both the Docker image and native
  testing used these). PaddleOCR officially supports up to 3.13; newer versions
  are not guaranteed.
- PostgreSQL **with the [pgvector](https://github.com/pgvector/pgvector) extension**
  — only required if running manually; Docker uses the `pgvector/pgvector:pg16`
  image, which has it built in already. For a manual Postgres install, follow
  pgvector's own install instructions for your OS (on macOS via Homebrew:
  `brew install pgvector`), then the app creates the extension in your database
  automatically on startup (`CREATE EXTENSION IF NOT EXISTS vector`) — no manual
  SQL needed once the extension is installed on the server.
- Ollama — developed and tested against `ollama version 0.32.13`; any reasonably
  recent version that supports the `qwen2.5:7b-instruct` and `nomic-embed-text` model
  families should work.
- Redis — Docker Compose starts it automatically; manual API/worker runs need a
  Redis server for durable pipeline jobs.

> **Known issue — PaddleOCR crashes inside Docker on Apple Silicon.** PaddleOCR's
> CPU inference engine reliably segfaults when run inside Docker Desktop's
> ARM64 Linux VM on an M-series Mac (confirmed: deterministic, not a
> concurrency or image-size issue — matches an open, unresolved upstream bug,
> [PaddlePaddle/Paddle#76111](https://github.com/PaddlePaddle/Paddle/issues/76111),
> in a nearly identical environment). The exact same OCR pipeline runs cleanly
> **natively** on the same machine. If table extraction crashes the `app`
> container, run the app manually (Option B) instead — table extraction has
> been verified working end-to-end that way. Markdown extraction, Q&A, and
> everything else work fine in Docker; this only affects the table-extraction
> step specifically, and only on this platform combination.

You can verify the installation using:

```bash
python3 --version
psql --version
ollama --version
```

Before starting the application:

- Make sure your PostgreSQL server is running.
- Make sure the Ollama service is running.

If any of the commands above fail, install the missing software before continuing with the setup.

---

# Running the Project

> **Note:** I developed and tested this project on **macOS**, so the commands below are for macOS.

You can run the project either with Docker (Postgres, Redis, the API, and a worker are containerized; Ollama stays native on your machine) or fully manually. Either way, Ollama must be installed and running natively on the host — it's not containerized, so it keeps GPU/Metal acceleration.

## Option A: Run with Docker

> See the known issue above if you're on an Apple Silicon Mac — table
> extraction specifically crashes in this setup; everything else works.

1. Install and start [Ollama](https://ollama.com) on your machine (`ollama serve`, or the desktop app).
2. Copy `.env.example` to `.env` and adjust values if needed — the defaults work out of the box.
3. Run:

```bash
docker compose up --build
```

This starts Postgres, Redis, the API, and a single pipeline worker; pulls the
required Ollama model (`OLLAMA_MODEL` in `.env`, default `qwen2.5:7b-instruct`)
into your host Ollama if it isn't already present; and starts the API at
`http://127.0.0.1:8000/docs`.

### Optional: host Unlimited-OCR in this project

The `unlimited-ocr` Compose profile runs the model server from this repository.
It downloads Baidu's approximately 6.87 GB model weights on first startup and
caches them in a Docker volume. This profile uses experimental CPU inference;
it can be very slow or exceed available memory. To enable it, set this in `.env`:

```text
UNLIMITED_OCR_URL=http://unlimited-ocr:10000
```

Then start the profile:

```bash
docker compose --profile unlimited-ocr up --build
```

Wait for `unlimited-ocr` to become healthy (`docker compose ps`) before
submitting scanned documents; the first download and model load can take a
while.

The native host server automatically selects CUDA, Apple MPS, or CPU when
those devices are available to its PyTorch runtime. The optional Compose
container runs on CPU. **Docker on macOS cannot pass Apple MPS into a Linux
container**, so for MPS on a Mac, run the model server natively (below) and
point the Dockerized API to `http://host.docker.internal:10000`. The runtime applies a guarded,
two-line compatibility patch to the pinned upstream Transformers code to
replace hard-coded CUDA image-mask transfers. CPU/MPS inference is experimental:
Baidu documents and tests CUDA, and other model operations or memory limits
may still prevent inference on a given device. If it fails, leave the OCR URL
unset to use local PaddleOCR, or use a compatible hosted SGLang server.

To run the model server natively (Python 3.10 recommended), create a separate
environment from the API dependencies:

```bash
python3.10 -m venv .ocr-venv
source .ocr-venv/bin/activate
pip install -r ocr_host/requirements.txt
UNLIMITED_OCR_DEVICE=auto uvicorn ocr_host.server:app --host 127.0.0.1 --port 10000
```

For a native API process, set `UNLIMITED_OCR_URL=http://127.0.0.1:10000`.
When the API runs in Docker and the model server runs on the host, use
`UNLIMITED_OCR_URL=http://host.docker.internal:10000`. The first server startup
downloads model code and weights; it can take a while and needs several GB of
free disk space.

---

## Option B: Run manually

This is the path to use if Docker hits the PaddleOCR crash described above —
it's also the one actually used to verify table extraction end-to-end.

## 1. Clone the repository

```bash
git clone https://github.com/<your-github-username>/Python_AI_DOC_INTELLIGENCE.git

cd Python_AI_DOC_INTELLIGENCE
```

---

## 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

---

## 3. Install the Project Dependencies

All the Python packages required to run this project are listed in the `requirements.txt` file.

Install everything with a single command:

```bash
pip install -r requirements.txt
```

This installs everything listed in `requirements.txt`:

- `fastapi` — the web framework
- `uvicorn` — the ASGI server that runs it
- `SQLAlchemy` — the ORM
- `psycopg[binary]` — the PostgreSQL driver
- `pydantic` — request/response models (comes with FastAPI, pinned explicitly)
- `pypdfium2` — PDF/image parsing, page rasterization, and native text
  extraction (Apache-2.0 — replaces `pymupdf`/`pymupdf4llm`, which are
  AGPL-3.0 and would obligate open-sourcing this app or buying a commercial
  license to distribute)
- `paddleocr` + `paddlepaddle` — OCR fallback (pages with no native text layer)
  and the OCR engine `img2table` uses for table detection
- `httpx` — HTTP client for Unlimited-OCR
- `celery[redis]` — durable background jobs and retries
- `img2table` — detects tables on the rendered page image (bordered pass,
  then a borderless fallback), independent of the text layer
- `pandas` — table cleanup/reshaping before structuring
- `openpyxl` — Excel (`.xlsx`) parsing
- `pgvector` — SQLAlchemy `Vector` column type + distance operators for hybrid
  search (page markdown and table text alike)
- `ollama` — the Ollama Python SDK
- `httpx` — used internally by the retry logic around Ollama calls
- `python-dotenv` — loads `.env`
- `python-multipart` — required by FastAPI for `multipart/form-data` file uploads

`paddleocr`/`paddlepaddle` pull in a genuinely heavy dependency tree (OpenCV,
`pyarrow`, `polars`, and PaddlePaddle's own ~100MB+ wheel) — noticeably
heavier than the Tesseract-based pipeline this replaces. That cost buys real
structured table extraction (validated JSON, not just flattened text) instead
of flat OCR text for scanned/complex pages.

The Streamlit UI (step 7 below) has its own separate dependency list in
`ui/requirements.txt` — just `streamlit` and `httpx` — kept out of the main
`requirements.txt` so the Docker-deployed API image doesn't carry a UI framework it
never imports.

---

## 4. Create the Database

Create a PostgreSQL database for the project — either a native install, or
reuse Docker's Postgres by running just that service and exposing its port
(this is the combination actually used to verify table extraction end-to-end,
since it sidesteps the PaddleOCR-in-Docker issue above while still avoiding a
native Postgres/pgvector install):

```bash
docker compose up -d db redis   # publishes Postgres; Redis backs the job queue
```

Otherwise, for a native install:

```sql
CREATE DATABASE doc_intelligence;
```

Then copy `.env.example` to `.env` and fill in your database credentials:

```bash
cp .env.example .env
```

```text
DB_USER=postgres
DB_PASSWORD=postgres
DB_BASEURL=localhost:5432
DB_NAME=doc_intelligence
CELERY_BROKER_URL=redis://localhost:6379/0
CELERY_RESULT_BACKEND=redis://localhost:6379/1
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=qwen2.5:7b-instruct
EMBEDDING_MODEL=nomic-embed-text
```

Tables are created automatically the first time the application starts — no migration step needed.

---

## 5. Install the Ollama Models

If this is your first time using Ollama, download the two models this project needs: the main model answers grounded chat questions, and a small dedicated embedding model powers the Chat tab's hybrid search.

```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

Before starting the application, make sure the Ollama service is running.

You can verify it using:

```bash
ollama list
```

---

## 6. Start the Application

Start the FastAPI server and, in a second terminal, its Redis-backed worker.
Redis must be running.

```bash
uvicorn app.main:app --reload
```

```bash
celery -A app.Services.background.celery_app worker --loglevel=INFO --concurrency=1
```

Once the server starts successfully, open the Swagger UI in your browser.

```
http://127.0.0.1:8000/docs
```

Swagger provides an interactive interface where you can test every API exposed by the application.

---

## 7. (Optional) Run the Web UI

A small Streamlit app lives in `ui/` as an alternative to Swagger — upload documents,
watch them move through the pipeline, view the extracted markdown, and chat with your
documents. It's a plain HTTP client of the API above; run it alongside the server
from step 6, in a separate terminal.

```bash
pip install -r ui/requirements.txt
streamlit run ui/streamlit_app.py
```

It defaults to `http://127.0.0.1:8000` for the API. If the API is running elsewhere
(e.g. via Docker), point it there instead:

```bash
API_BASE_URL=http://127.0.0.1:8000 streamlit run ui/streamlit_app.py
```

### What the screen looks like

The app has two tabs, **Documents** and **Chat**.

**Documents** is an upload box above a table — one row per uploaded document, with
its name, current status, and up to two actions:

- **Extract** — a single button that drives the whole pipeline behind the scenes
  (page creation → markdown extraction), appearing as whatever the next step
  actually is. No manual page-by-page buttons to click through.
- **View** — appears once a document reaches `MARKDOWN_EXTRACTED`. Opens a detail
  screen split in two: the original document's page images on the left (with a
  page-number selector), and that page's markdown rendered on the right — real
  headings, bold text, and tables, not a flat text dump. Excel-derived documents
  have no page images, so their detail view shows just the rendered markdown with
  its own page selector.

**Chat** lets you pick a set of already-processed documents as sources and ask
natural-language questions, with answers grounded in and cited back to specific
pages of your chosen sources (see `POST /ask` below).

---

# API Endpoints

Once the application is running, FastAPI automatically generates Swagger documentation.

Open the following URL in your browser:

```
http://127.0.0.1:8000/docs
```

The APIs below follow the normal document processing flow.

---

## 1. Upload Document

**POST** `/documents`

This is the starting point of the document processing pipeline.

Upload a document using `multipart/form-data`.

### What it does

- Accepts a PDF, JPEG, PNG, or Excel (`.xlsx`) file (validated by content, not by
  `Content-Type` header — anything else is rejected with `415 Unsupported Media
  Type`; `.xlsx` detection also checks the filename, since its underlying format is
  a ZIP container indistinguishable from other ZIP-based formats by content alone).
- Reads the file as bytes.
- Creates a new document in the database.
- Returns the generated Document ID.

### Input

- PDF, JPEG, PNG, or Excel (`.xlsx`) file

### Returns

```json
{
  "filename": "...",
  "Content_type": "application/pdf",
  "document_id": "..."
}
```

The returned **Document ID** is required for the remaining APIs.

---

## 2. Create Pages

**POST** `/documents/{document_id}/pages`

Once the document is uploaded, this endpoint reads the uploaded document and creates one page record for every page.

This runs synchronously (no Ollama call involved, so it's fast even for larger
documents) and returns once page creation is complete.

### What it does

- For PDF/JPEG/PNG: splits the document into individual pages (a single JPEG/PNG
  upload becomes a 1-page document), converts every page into a PNG image, and
  stores each page in the Pages table with `process_stage` set to `PAGES_CREATED` —
  markdown still needs to be extracted from these via step 3 below.
- For Excel (`.xlsx`): each worksheet becomes one "page," rendered directly as a
  markdown table (no image, no LLM call — spreadsheet data is already structured
  text). Since there's nothing left to extract from an image, the document jumps
  straight to `process_stage` `MARKDOWN_EXTRACTED`, skipping step 3 entirely.

### Path Parameter

- `document_id`

### Body (optional)

```json
{
  "password": "..."
}
```
Only needed if the uploaded PDF is password-protected. Omit the body entirely for
unencrypted files. A password-protected PDF submitted without this (or with the
wrong password) returns `400` with a clear message instead of processing the file.

### Returns

```json
{
  "document_id": "...",
  "status": "PAGES_CREATED"
}
```

---

## 3. Extract Markdown

**POST** `/documents/{document_id}/markdown`

This endpoint extracts text for every page created in the previous step.

It runs in the background (the endpoint returns immediately and the actual work
continues after the response is sent) mainly so a large document doesn't hold an
HTTP connection open — in practice this step is now fast (a handful of seconds for
a multi-page document, typically well under a second per page), since neither the
native-text path nor the default PaddleOCR fallback involves an LLM call. Poll
`GET /documents/{document_id}` or `GET /documents/{document_id}/pages` to watch
progress and see the final result.

### What it does

- Validates the document is ready and not already being processed, then marks it
  `MARKDOWN_EXTRACTION_IN_PROGRESS` and schedules the extraction as a background task.
- Re-opens the document's original bytes and reads every page: for pages with a
  native text layer (most born-digital PDFs), `pypdfium2` reads the text
  directly — fast, zero OCR misreads, but plain text rather than structured
  markdown. For pages with no text layer (scanned PDFs, JPEG/PNG uploads), it
  falls back to local PaddleOCR by default (or optional Unlimited-OCR service).
  Stores the markdown
  for each page as soon as that page finishes
  (visible via `GET .../pages` while still running), and computes an embedding for
  it (used by the Chat tab's hybrid search).
- On success, sets `process_stage` to `MARKDOWN_EXTRACTED`. On failure, sets it to
  `MARKDOWN_EXTRACTION_FAILED` with a `process_note` explaining what went wrong.

### Path Parameter

- `document_id`

### Returns — `202 Accepted`

```json
{
  "document_id": "...",
  "process_stage": "MARKDOWN_EXTRACTION_IN_PROGRESS"
}
```
A `409` is returned instead if this document is already being processed.

---

## 4. Extract Tables

**POST** `/documents/{document_id}/tables`

Runs after markdown extraction completes — detects and structures tables on
every page (PDF/image documents only; Excel has nothing to detect tables on).

### What it does

- Requires the document to be at `MARKDOWN_EXTRACTED` (or retrying from
  `TABLES_EXTRACTION_FAILED`); otherwise `400`.
- For each page, runs PaddleOCR + img2table table detection (bordered pass,
  then a borderless fallback), then structures each detected table: a 2-column
  key/value layout is parsed directly (no LLM); everything else goes through
  an LLM-structuring prompt, validated by confirming every original cell value
  survives in the output. If validation fails, stores the raw rows instead and
  flags the document `needs_review`.
- Also runs a best-effort, local-LLM document-type classification once
  extraction completes (never fails the pipeline stage on its own).
- On success, sets `process_stage` to `TABLES_EXTRACTED`. On failure, sets it
  to `TABLES_EXTRACTION_FAILED` with a `process_note`.

### Returns — `202 Accepted`

```json
{
  "document_id": "...",
  "process_stage": "TABLES_EXTRACTION_IN_PROGRESS"
}
```

**Known limitation:** table detection works well for data-dense tables with a
real grid (invoices, deal confirmations, statements) but currently misses
tables that use only thin horizontal rules with long, wrapped multi-line text
per cell (common in academic/LaTeX-style documents) — img2table's detection
algorithms don't recognize that layout as a table at all, so it's a detection
gap rather than a validation failure (no `needs_review` flag — nothing is found
to flag).

---

## 5. Read Back Results

A few read-only endpoints exist so processing results can be inspected without querying the database directly:

- **GET** `/documents` — list all documents, including `process_note` (diagnostic
  detail for failed background steps), `document_type`, and `needs_review`.
- **GET** `/documents/{document_id}` — a single document's metadata and status. This
  is the endpoint to poll after triggering markdown or table extraction. The
  `202` response includes a `job_id`; Redis retains queued work across API/worker
  restarts and failed work is retried up to two times.
- **GET** `/documents/{document_id}/pages` — a document's pages and their markdown.
  While extraction is running in the background, this reflects progress
  page-by-page; includes `extraction_method` (`native`/`ocr`) and `needs_review`.
- **GET** `/documents/{document_id}/pages/{page_number}/image` — the raw PNG for one
  page. Excel-derived pages have no image (`404`) — their content only exists as
  markdown.
- **GET** `/documents/{document_id}/tables` — every structured table record for a
  document (`table_index`, `record_index`, `fields`, `extraction_method`,
  `validated`). `404` if none have been extracted yet.
- **GET** `/documents/{document_id}/tables/export?format=csv|json` — the same
  data as a downloadable file.

---

## 6. Search & Analytics

- **GET** `/search?q=...&document_type=...&top_k=20` — hybrid full-text + vector
  search across every processed document's pages and tables, no pre-selected
  sources required. Returns ranked snippets, not a generated answer — this is
  discovery/lookup, distinct from `/ask`'s cited Q&A over hand-picked sources.
- **GET** `/analytics/summary` — aggregate counts by processing stage, average pages per document, extraction success rate (documents that reached `MARKDOWN_EXTRACTED`), and documents processed in the last 30 days. All computed directly from the database, no LLM involved.
- **POST** `/ask` — ask a natural-language question grounded in a hand-picked set of `document_ids` (required — this is the only cited-chat mode). Retrieval is **hybrid**: Postgres full-text search (`ts_rank_cd`) and pgvector cosine-similarity search each run independently over the sources' page markdown *and* extracted table text, and all four ranked lists are fused with Reciprocal Rank Fusion (RRF) — so both exact-identifier matches and paraphrased/semantic matches are found, with per-answer citations back to the source page. Optionally pass `history` (prior turns) for follow-up questions. This is what powers the Streamlit UI's Chat tab.
- **GET** `/dashboard` — a small HTML dashboard (stat tiles, charts, and a question box for `/ask`).

---

## A note on throughput

Both extraction steps run as Redis-backed Celery jobs, so a slow document
doesn't block the HTTP request or the rest of the API. Queued jobs survive
worker restarts, failed jobs retry twice, and progress is visible by polling.
Markdown extraction is fast either way it resolves: the native-text
path (most born-digital PDFs) does no OCR and no LLM call at all, and the
OCR-fallback path (scanned PDFs, JPEG/PNG uploads) uses local PaddleOCR by
default. To use Baidu's Unlimited-OCR 2 instead, set `UNLIMITED_OCR_URL` to the
project-hosted profile or a compatible OpenAI-style SGLang server. It processes up to
`UNLIMITED_OCR_BATCH_PAGES` scanned pages together (default 10); native PDF text
continues to be extracted locally. The model is not bundled in the API
container because the upstream optimized serving setup uses CUDA/SGLang; the
included Transformers server is an experimental, project-managed alternative
for hosts with PyTorch CPU/MPS/CUDA support. When the URL is unset, local
PaddleOCR remains the fallback. Table extraction continues to use PaddleOCR +
img2table and is considerably slower per page (PaddleOCR
table detection plus, for non-key/value tables, an LLM-structuring call per
table) — budget tens of seconds to a few minutes per page depending on how
many tables a page has.

The LLM is called in three places: table structuring (one call per non-key/value
table during `POST .../tables`), document-type classification (one call per
document, best-effort), and the Chat tab's `POST /ask` (one call per question
to generate the grounded answer). `OLLAMA_MODEL` is deliberately a small, text-only,
non-"thinking" instruct model (`qwen2.5:7b-instruct`) rather than a
vision-capable or reasoning model — nothing in this app sends images to the
LLM anymore, and a "thinking" model's internal chain-of-thought reasoning
before answering measurably hurts latency for zero benefit on a
retrieval-grounded Q&A task with no math or multi-step logic involved
(measured on this hardware: ~30 seconds per question with `qwen2.5:7b-instruct`
versus 17+ minutes with a vision/thinking model, for the same question and
excerpts). Answers can still take tens of seconds, since this is still a real
generation call on local (often CPU-only) hardware — the Streamlit UI's Chat
tab shows a spinner and a generous client-side timeout to account for this.

By default Ollama serves one request at a time (`-np 1`), so concurrent
questions (or documents processing at the same time as a question) queue
behind each other on the model server. If your hardware can support it,
increasing Ollama's own parallelism (`OLLAMA_NUM_PARALLEL`, or `-np` when
launching the server) is a separate, operator-side change that would let
these run concurrently.

---

# Typical Workflow

When testing the project, call the APIs in the following order:

1. Upload Document
2. Create Pages *(PDF/JPEG/PNG only — Excel skips straight to step 3's end state)*
3. Extract Markdown
4. Extract Tables *(PDF/JPEG/PNG only — Excel has nothing to detect tables on)*

Once a document reaches `MARKDOWN_EXTRACTED`, it's already usable as a source in
`POST /ask`; table extraction adds structured table data on top (searchable,
exportable) but isn't required for Q&A to work.

Once a few documents have gone through the pipeline, open `http://127.0.0.1:8000/dashboard` to see summary analytics and ask questions about them, or use `GET /search` to look across everything at once.

---

# Project Documentation

I have documented the project in a few simple documents that explain the idea behind it and how it is implemented.

- `docs/Purpose.md` — Why I started this project.
- `docs/PlannedSolution.md` — The approach I planned before implementation.
- `docs/Architecture.md` — A simple overview of how the application is organized.

---

# Current Status

The core Intelligent Document Processing (IDP) pipeline has been implemented.

The application currently supports:

- Uploading PDF, image, or Excel documents.
- Splitting PDFs/images into individual pages; converting Excel sheets straight to markdown.
- Generating high-resolution PNG images for each PDF/image page (for display in the UI).
- Extracting markdown from each page — native PDF text layer when present (`pypdfium2`), local PaddleOCR fallback by default, or optional Unlimited-OCR service.
- Detecting and structuring tables per page (PaddleOCR + img2table), with a
  deterministic key/value path, an LLM-structuring path with validation against
  the source cells, and a safe raw-rows fallback flagged for review.
- Best-effort document-type classification using the local LLM.
- Computing an embedding per page and per table for hybrid search.
- Reading back documents, pages, page images, and extracted tables via the API; exporting tables as CSV/JSON.
- Searching across every processed document (hybrid full-text + vector, no pre-selected sources) for ranked pages/tables.
- Answering natural-language questions as grounded, cited chat over hand-picked sources using hybrid full-text + vector (RRF) search over both page markdown and table data — plus a small analytics dashboard.
- A Streamlit web UI (`ui/`) for uploading, driving the pipeline with a single Extract action, viewing rendered markdown/structured JSON side-by-side with the source document, searching, and chatting — as an alternative to Swagger.
- Running via Docker Compose (Postgres + the app; Ollama stays native on the host) for everything except table extraction on Apple Silicon (see the known issue under Prerequisites) — or fully natively.

The project will continue to evolve with improved table-detection coverage
(currently misses non-grid, academic-style tables) and further enhancements
to the overall document processing workflow.

---

# Thank You

If you took the time to explore this project, thank you.

I built this project to learn, experiment, and gain a deeper understanding of AI-powered document processing. If you have suggestions, ideas, or feedback, I'd be happy to hear them.
