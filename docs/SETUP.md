# Setup

How to run the API, worker, and optional UI locally. For what the system does and why, see the [README](../README.md); for endpoint details, see [API.md](API.md).

---

## Prerequisites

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

## Running the Project

> **Note:** I developed and tested this project on **macOS**, so the commands below are for macOS.

You can run the project either with Docker (Postgres, Redis, the API, and a worker are containerized; Ollama stays native on your machine) or fully manually. Either way, Ollama must be installed and running natively on the host — it's not containerized, so it keeps GPU/Metal acceleration.

### Option A: Run with Docker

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

#### Optional: host Unlimited-OCR in this project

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

### Option B: Run manually

This is the path to use if Docker hits the PaddleOCR crash described above —
it's also the one actually used to verify table extraction end-to-end.

#### 1. Clone the repository

```bash
git clone https://github.com/Kadasiddha/doc-intelligence.git

cd doc-intelligence
```

---

#### 2. Create a virtual environment

```bash
python3 -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

---

#### 3. Install the Project Dependencies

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
- `httpx` — HTTP client for Unlimited-OCR and the retry logic around Ollama calls
- `celery[redis]` — durable background jobs and retries
- `img2table` — detects tables on the rendered page image (bordered pass,
  then a borderless fallback; a third project-specific pass handles
  horizontal-rule-only tables), independent of the text layer
- `pandas` — table cleanup/reshaping before structuring
- `openpyxl` — Excel (`.xlsx`) parsing
- `pgvector` — SQLAlchemy `Vector` column type + distance operators for hybrid
  search (page markdown and table text alike)
- `ollama` — the Ollama Python SDK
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

#### 4. Create the Database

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

#### 5. Install the Ollama Models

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

#### 6. Start the Application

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

#### 7. (Optional) Run the Web UI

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

##### What the screen looks like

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
pages of your chosen sources (see `POST /ask` in [API.md](API.md)).

---
