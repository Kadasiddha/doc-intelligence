# API Reference

Interactive Swagger docs are served at `http://127.0.0.1:8000/docs` once the app is running (see [SETUP.md](SETUP.md)).

---

## Typical Workflow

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

---

## Endpoints

Once the application is running, FastAPI automatically generates Swagger documentation.

Open the following URL in your browser:

```
http://127.0.0.1:8000/docs
```

The APIs below follow the normal document processing flow.

---

### 1. Upload Document

**POST** `/documents`

This is the starting point of the document processing pipeline.

Upload a document using `multipart/form-data`.

#### What it does

- Accepts a PDF, JPEG, PNG, or Excel (`.xlsx`) file (validated by content, not by
  `Content-Type` header — anything else is rejected with `415 Unsupported Media
  Type`; `.xlsx` detection also checks the filename, since its underlying format is
  a ZIP container indistinguishable from other ZIP-based formats by content alone).
- Reads the file as bytes.
- Creates a new document in the database.
- Returns the generated Document ID.

#### Input

- PDF, JPEG, PNG, or Excel (`.xlsx`) file

#### Returns

```json
{
  "filename": "...",
  "Content_type": "application/pdf",
  "document_id": "..."
}
```

The returned **Document ID** is required for the remaining APIs.

---

### 2. Create Pages

**POST** `/documents/{document_id}/pages`

Once the document is uploaded, this endpoint reads the uploaded document and creates one page record for every page.

This runs synchronously (no Ollama call involved, so it's fast even for larger
documents) and returns once page creation is complete.

#### What it does

- For PDF/JPEG/PNG: splits the document into individual pages (a single JPEG/PNG
  upload becomes a 1-page document), converts every page into a PNG image, and
  stores each page in the Pages table with `process_stage` set to `PAGES_CREATED` —
  markdown still needs to be extracted from these via step 3 below.
- For Excel (`.xlsx`): each worksheet becomes one "page," rendered directly as a
  markdown table (no image, no LLM call — spreadsheet data is already structured
  text). Since there's nothing left to extract from an image, the document jumps
  straight to `process_stage` `MARKDOWN_EXTRACTED`, skipping step 3 entirely.

#### Path Parameter

- `document_id`

#### Body (optional)

```json
{
  "password": "..."
}
```
Only needed if the uploaded PDF is password-protected. Omit the body entirely for
unencrypted files. A password-protected PDF submitted without this (or with the
wrong password) returns `400` with a clear message instead of processing the file.

#### Returns

```json
{
  "document_id": "...",
  "status": "PAGES_CREATED"
}
```

---

### 3. Extract Markdown

**POST** `/documents/{document_id}/markdown`

This endpoint extracts text for every page created in the previous step.

It runs in the background (the endpoint returns immediately and the actual work
continues after the response is sent) mainly so a large document doesn't hold an
HTTP connection open — in practice this step is now fast (a handful of seconds for
a multi-page document, typically well under a second per page), since neither the
native-text path nor the default PaddleOCR fallback involves an LLM call. Poll
`GET /documents/{document_id}` or `GET /documents/{document_id}/pages` to watch
progress and see the final result.

#### What it does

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

#### Path Parameter

- `document_id`

#### Returns — `202 Accepted`

```json
{
  "document_id": "...",
  "process_stage": "MARKDOWN_EXTRACTION_IN_PROGRESS"
}
```
A `409` is returned instead if this document is already being processed.

---

### 4. Extract Tables

**POST** `/documents/{document_id}/tables`

Runs after markdown extraction completes — detects and structures tables on
every page (PDF/image documents only; Excel has nothing to detect tables on).

#### What it does

- Requires the document to be at `MARKDOWN_EXTRACTED` (or retrying from
  `TABLES_EXTRACTION_FAILED`); otherwise `400`.
- For each page, runs PaddleOCR + img2table table detection (bordered pass,
  then a borderless fallback, then a ruled-text pass for horizontal-rule-only tables), then structures each detected table: a 2-column
  key/value layout is parsed directly (no LLM); everything else goes through
  an LLM-structuring prompt, validated by confirming every original cell value
  survives in the output. If validation fails, stores the raw rows instead and
  flags the document `needs_review`.
- Also runs a best-effort, local-LLM document-type classification once
  extraction completes (never fails the pipeline stage on its own).
- On success, sets `process_stage` to `TABLES_EXTRACTED`. On failure, sets it
  to `TABLES_EXTRACTION_FAILED` with a `process_note`.

#### Returns — `202 Accepted`

```json
{
  "document_id": "...",
  "process_stage": "TABLES_EXTRACTION_IN_PROGRESS"
}
```

**Detection passes:** img2table's bordered pass runs first, then its
borderless pass. If neither keeps a table on a page, a third pass
(`app/Services/ruled_text_tables.py`) looks for "ruled text-block" tables:
thin horizontal rules only, with long wrapped prose per cell (booktabs/LaTeX
style). That pass assumes left-aligned columns and visible row padding, and it
has been tested on constructed fixtures, not a broad real-world corpus.
Centered columns or tables without extra row spacing may still be missed.

---

### 5. Read Back Results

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

### 6. Search & Analytics

- **GET** `/search?q=...&document_type=...&top_k=20` — hybrid full-text + vector
  search across every processed document's pages and tables, no pre-selected
  sources required. Returns ranked snippets, not a generated answer — this is
  discovery/lookup, distinct from `/ask`'s cited Q&A over hand-picked sources.
- **GET** `/analytics/summary` — aggregate counts by processing stage, average pages per document, extraction success rate (documents that reached `MARKDOWN_EXTRACTED`), and documents processed in the last 30 days. All computed directly from the database, no LLM involved.
- **POST** `/ask` — ask a natural-language question grounded in a hand-picked set of `document_ids` (required — this is the only cited-chat mode). Retrieval is **hybrid**: Postgres full-text search (`ts_rank_cd`) and pgvector cosine-similarity search each run independently over the sources' page markdown *and* extracted table text, and all four ranked lists are fused with Reciprocal Rank Fusion (RRF) — so both exact-identifier matches and paraphrased/semantic matches are found, with per-answer citations back to the source page. Optionally pass `history` (prior turns) for follow-up questions. This is what powers the Streamlit UI's Chat tab.
- **GET** `/dashboard` — a small HTML dashboard (stat tiles, charts, and a question box for `/ask`).

---

## Throughput and LLM usage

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
