# AI-Document-Intelligence-API

This is an Intelligent Document Processing (IDP) backend project I built to understand how Large Language Models (LLMs) can be used to automate business document workflows.

While working on enterprise applications, I realized that many business processes still depend on manually reading PDF documents and entering required details into other systems. I wanted to understand how this entire pipeline works under the hood, so I built this API from scratch.

Instead of using a ready-made solution, I implemented every major step involved in an IDP pipeline—from PDF/Excel ingestion and page-by-page rendering to markdown extraction (native PDF text with a local OCR fallback) and grounded, cited Q&A over the results using a local LLM.

---

# What I've Built

Currently, the project can:

- Upload PDF, image, or Excel documents.
- Store uploaded documents in PostgreSQL.
- Split PDFs/images into individual pages; convert Excel sheets directly to markdown.
- Convert each PDF/image page into a high-resolution PNG image (for display in the UI).
- Extract real markdown from each page — reads a PDF's native text layer directly
  when present (headings, bold, genuine tables, zero OCR misreads), and falls back
  to local Tesseract OCR only for pages with no text layer (scanned PDFs, JPEG/PNG
  uploads) — no LLM call needed for this step either way.
- Compute an embedding per page for hybrid search.
- Read back documents, pages, and page images through the API.
- Answer natural-language questions as grounded, cited chat over hand-picked
  sources, using hybrid full-text + vector search fused with Reciprocal Rank
  Fusion (RRF) — the only Q&A path, and the only place an LLM is called at all.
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
  ├─ PDF/Image with a native text layer → read text directly (pymupdf4llm)
  ├─ PDF/Image with no text layer (scanned) → Tesseract OCR fallback
  └─ Excel → direct conversion (sheet is already structured text)
      │
      ▼
Compute Embedding (for hybrid search in Chat)
      │
      ▼
Ask questions any time via grounded, cited Chat
(hybrid full-text + vector search, fused with RRF — the only LLM call in the
 whole pipeline; there's no separate structured-extraction step anymore)
```

---

# Technology Stack

Category	Technology
Language	Python 3
Framework	FastAPI
Database	PostgreSQL
ORM	SQLAlchemy
PDF Processing	PyMuPDF / pymupdf4llm
AI Runtime	Ollama
Vector Search	pgvector
Data Format	Markdown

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

- Python 3 — only required if running manually (Option B below). If running via
  Docker (Option A), the app container already pins Python 3.12 in the Dockerfile
  and no local Python install is needed. Manual/venv setup here was developed and
  tested with Python 3.14.6, but any reasonably recent Python 3.x should work.
- PostgreSQL **with the [pgvector](https://github.com/pgvector/pgvector) extension**
  — only required if running manually; Docker (Option A) uses the
  `pgvector/pgvector:pg16` image, which has it built in already. For a manual
  Postgres install, follow pgvector's own install instructions for your OS (on
  macOS via Homebrew: `brew install pgvector`), then the app creates the extension
  in your database automatically on startup (`CREATE EXTENSION IF NOT EXISTS
  vector`) — no manual SQL needed once the extension is installed on the server.
- **Tesseract OCR** — only required if running manually; Docker installs it inside
  the image automatically. On macOS: `brew install tesseract`. On Debian/Ubuntu:
  `apt-get install tesseract-ocr`. Only used as a fallback for pages with no
  native text layer (scanned PDFs, JPEG/PNG uploads) — most born-digital PDFs
  never touch it.
- Ollama — developed and tested against `ollama version 0.32.13`; any reasonably
  recent version that supports the `qwen2.5:7b-instruct` and `nomic-embed-text` model
  families should work.

You can verify the installation using:

```bash
python3 --version
psql --version
tesseract --version
ollama --version
```

Before starting the application:

- Make sure your PostgreSQL server is running.
- Make sure the Ollama service is running.

If any of the commands above fail, install the missing software before continuing with the setup.

---

# Running the Project

> **Note:** I developed and tested this project on **macOS**, so the commands below are for macOS.

You can run the project either with Docker (Postgres + the app are containerized, Ollama stays native on your machine) or fully manually. Either way, Ollama must be installed and running natively on the host — it's not containerized, so it keeps GPU/Metal acceleration.

## Option A: Run with Docker

1. Install and start [Ollama](https://ollama.com) on your machine (`ollama serve`, or the desktop app).
2. Copy `.env.example` to `.env` and adjust values if needed — the defaults work out of the box.
3. Run:

```bash
docker compose up --build
```

This starts Postgres, pulls the required Ollama model (`OLLAMA_MODEL` in `.env`, default `qwen2.5:7b-instruct`) into your host Ollama if it isn't already present, creates the database tables automatically, and starts the API at `http://127.0.0.1:8000/docs`.

---

## Option B: Run manually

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
- `pymupdf` — PDF/image parsing and page rasterization
- `pymupdf4llm` — markdown extraction: reads a PDF's native text layer directly
  when present, and falls back to its own bundled Tesseract-based OCR (the
  Tesseract binary itself is a separate system dependency — see Prerequisites)
  for pages with no text layer
- `openpyxl` — Excel (`.xlsx`) parsing
- `pgvector` — SQLAlchemy `Vector` column type + distance operators for the Chat
  tab's hybrid search
- `ollama` — the Ollama Python SDK
- `httpx` — used internally by the retry logic around Ollama calls
- `python-dotenv` — loads `.env`
- `python-multipart` — required by FastAPI for `multipart/form-data` file uploads

`pymupdf4llm`'s layout-detection sub-dependency pulls in `numpy` and
`onnxruntime` (~130MB combined) — noticeably heavier than the `pytesseract` it
replaces, but this is what buys the native-text-layer path and real markdown
table detection instead of flat OCR text.

The Streamlit UI (step 7 below) has its own separate dependency list in
`ui/requirements.txt` — just `streamlit` and `httpx` — kept out of the main
`requirements.txt` so the Docker-deployed API image doesn't carry a UI framework it
never imports.

---

## 4. Create the Database

Create a PostgreSQL database for the project.

For example:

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

Start the FastAPI server.

```bash
uvicorn app.main:app --reload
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
native-text path nor the OCR-fallback path involves an LLM call. Poll
`GET /documents/{document_id}` or `GET /documents/{document_id}/pages` to watch
progress and see the final result.

### What it does

- Validates the document is ready and not already being processed, then marks it
  `MARKDOWN_EXTRACTION_IN_PROGRESS` and schedules the extraction as a background task.
- Re-opens the document's original bytes and runs `pymupdf4llm` over every page:
  for pages with a native text layer (most born-digital PDFs), it reads the text
  directly and reconstructs real markdown — headings, bold, bullet lists, genuine
  tables — with no OCR and no misreads. For pages with no text layer (scanned PDFs,
  JPEG/PNG uploads), it automatically falls back to local Tesseract OCR. No LLM
  call either way. Stores the markdown for each page as soon as that page finishes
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

## 4. Read Back Results

A few read-only endpoints exist so processing results can be inspected without querying the database directly:

- **GET** `/documents` — list all documents, including `process_note` (diagnostic
  detail for failed background steps).
- **GET** `/documents/{document_id}` — a single document's metadata and status. This
  is the endpoint to poll after triggering markdown extraction.
- **GET** `/documents/{document_id}/pages` — a document's pages and their markdown.
  While markdown extraction is running in the background, this reflects progress
  page-by-page.
- **GET** `/documents/{document_id}/pages/{page_number}/image` — the raw PNG for one
  page. Excel-derived pages have no image (`404`) — their content only exists as
  markdown.

---

## 5. Analytics & Q&A

- **GET** `/analytics/summary` — aggregate counts by processing stage, average pages per document, extraction success rate (documents that reached `MARKDOWN_EXTRACTED`), and documents processed in the last 30 days. All computed directly from the database, no LLM involved.
- **POST** `/ask` — ask a natural-language question grounded in a hand-picked set of `document_ids` (required — this is the only Q&A mode). Retrieval is **hybrid**: Postgres full-text search (`ts_rank_cd`) and pgvector cosine-similarity search each run independently over the sources' page markdown, and the two ranked lists are fused with Reciprocal Rank Fusion (RRF) — so both exact-identifier matches and paraphrased/semantic matches are found, with per-answer citations back to the source page. Optionally pass `history` (prior turns) for follow-up questions. This is what powers the Streamlit UI's Chat tab, and the only place an LLM is called in the whole application.
- **GET** `/dashboard` — a small HTML dashboard (stat tiles, charts, and a question box for `/ask`).

---

## A note on throughput

Markdown extraction runs as a background task, so a slow document doesn't block
the HTTP request or the rest of the API, and progress is visible by polling.
It's fast either way it resolves: the native-text path (most born-digital PDFs)
does no OCR and no LLM call at all, and the OCR-fallback path (scanned PDFs,
JPEG/PNG uploads) is local Tesseract, also with no LLM call — a multi-page
document typically finishes in a few seconds total either way (measured: 13
pages in ~5 seconds).

With structured extraction removed, the only remaining LLM call in the whole
application is the Chat tab's `POST /ask` — one call per question to generate
the grounded answer. `OLLAMA_MODEL` is deliberately a small, text-only,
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

That's the whole ingestion pipeline — there's no separate structured-extraction
or setup step. Once a document reaches `MARKDOWN_EXTRACTED`, it's ready to
include as a source in `POST /ask`.

Once a few documents have gone through the pipeline, open `http://127.0.0.1:8000/dashboard` to see summary analytics and ask questions about them.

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
- Extracting real markdown from each page — native PDF text layer when present, local Tesseract OCR fallback otherwise — no LLM call for this step either way.
- Computing an embedding per page for hybrid search.
- Reading back documents, pages, and page images via the API.
- Answering natural-language questions as grounded, cited chat over hand-picked sources using hybrid full-text + vector (RRF) search — plus a small analytics dashboard.
- A Streamlit web UI (`ui/`) for uploading, driving the pipeline with a single Extract action, and viewing the rendered markdown side-by-side with the source document — plus a chat tab, as an alternative to Swagger.
- Running via Docker Compose (Postgres + the app; Ollama stays native on the host).

The project will continue to evolve with improved extraction quality and further enhancements to the overall document processing workflow.

---

# Thank You

If you took the time to explore this project, thank you.

I built this project to learn, experiment, and gain a deeper understanding of AI-powered document processing. If you have suggestions, ideas, or feedback, I'd be happy to hear them.
