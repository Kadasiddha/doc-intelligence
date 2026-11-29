import csv
import io
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException, Response, BackgroundTasks
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy import text
from uuid import UUID

from app.Configuration.DBConfig import engine
from app.DBModels import Base
from app.Services.documentservice import DocumentService
from app.Services.pageservice import PageService
from app.Services.analyticsservice import AnalyticsService
from app.Services.background import run_pipeline_step
from app.Services.exceptions import (
    AlreadyInProgressError,
    InvalidPipelineStateError,
    PdfPasswordRequiredError,
    UnsupportedFileTypeError,
)

logging.basicConfig(level=logging.INFO)


class PageCreateRequest(BaseModel):
    password: str | None = None


class ChatTurn(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str
    document_ids: list[UUID]
    history: list[ChatTurn] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="AI Document Intelligence API",
    description="""
An AI-powered backend application for processing PDF and Excel documents through
document upload, page generation, and markdown extraction (native PDF text with
an OCR fallback for scanned/image content) — with grounded, cited Q&A over the
extracted markdown via hybrid full-text and vector search.
""",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory="app/static"), name="static")


def not_found(ex: ValueError):
    return HTTPException(status_code=404, detail=str(ex))


@app.get("/")
def root():
    return {
        "status": "running"
    }


@app.get("/dashboard")
def dashboard():
    return FileResponse("app/static/dashboard.html")


@app.post("/documents")
async def upload_file(file: UploadFile = File(...)):
    pdf_bytes = await file.read()
    documentservice = DocumentService()
    try:
        document_id = documentservice.upload_document(file.filename, pdf_bytes)
        return {
            "filename": file.filename,
            "Content_type": file.content_type,
            "document_id": str(document_id)
        }
    except UnsupportedFileTypeError as ex:
        raise HTTPException(status_code=415, detail=str(ex))
    except ValueError as ex:
        raise HTTPException(status_code=409, detail=str(ex))


@app.get("/documents")
def get_all_documents():
    service = DocumentService()
    return service.get_all_documents()


@app.get("/documents/{document_id}")
def get_document(document_id: UUID):
    service = DocumentService()
    try:
        return service.get_document(document_id)
    except ValueError as ex:
        raise not_found(ex)


@app.post("/documents/{document_id}/pages")
def create_pages(document_id: UUID, data: PageCreateRequest | None = None):
    page_service = PageService()
    password = data.password if data else None
    try:
        page_service.upload_pages(document_id, password=password)
    except PdfPasswordRequiredError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except UnsupportedFileTypeError as ex:
        raise HTTPException(status_code=415, detail=str(ex))
    except ValueError as ex:
        raise not_found(ex)

    return {
        "document_id": document_id,
        "status": "PAGES_CREATED"
    }


@app.get("/documents/{document_id}/pages")
def get_pages(document_id: UUID):
    page_service = PageService()
    try:
        return page_service.get_pages(document_id)
    except ValueError as ex:
        raise not_found(ex)


@app.get("/documents/{document_id}/pages/{page_number}/image")
def get_page_image(document_id: UUID, page_number: int):
    page_service = PageService()
    try:
        image_bytes = page_service.get_page_image(document_id, page_number)
    except ValueError as ex:
        raise not_found(ex)

    return Response(content=image_bytes, media_type="image/png")


@app.post("/documents/{document_id}/markdown", status_code=202)
def extract_markdown(document_id: UUID, background_tasks: BackgroundTasks):
    page_service = PageService()
    try:
        page_service.start_markdown_extraction(document_id)
    except AlreadyInProgressError as ex:
        raise HTTPException(status_code=409, detail=str(ex))
    except ValueError as ex:
        raise not_found(ex)

    background_tasks.add_task(
        run_pipeline_step,
        document_id,
        "MARKDOWN_EXTRACTION_FAILED",
        lambda: page_service.extract_markdown(document_id),
    )
    return {
        "document_id": document_id,
        "process_stage": "MARKDOWN_EXTRACTION_IN_PROGRESS"
    }


@app.post("/documents/{document_id}/tables", status_code=202)
def extract_tables(document_id: UUID, background_tasks: BackgroundTasks):
    page_service = PageService()
    try:
        page_service.start_table_extraction(document_id)
    except AlreadyInProgressError as ex:
        raise HTTPException(status_code=409, detail=str(ex))
    except InvalidPipelineStateError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    except ValueError as ex:
        raise not_found(ex)

    background_tasks.add_task(
        run_pipeline_step,
        document_id,
        "TABLES_EXTRACTION_FAILED",
        lambda: page_service.extract_tables(document_id),
    )
    return {
        "document_id": document_id,
        "process_stage": "TABLES_EXTRACTION_IN_PROGRESS"
    }


@app.get("/documents/{document_id}/tables")
def get_tables(document_id: UUID):
    page_service = PageService()
    try:
        return page_service.get_tables(document_id)
    except ValueError as ex:
        raise not_found(ex)


@app.get("/documents/{document_id}/tables/export")
def export_tables(document_id: UUID, format: str = "json"):
    page_service = PageService()
    try:
        tables = page_service.get_tables(document_id)
    except ValueError as ex:
        raise not_found(ex)

    if format == "csv":
        fieldnames = sorted({key for t in tables for key in t["fields"].keys()})
        buffer = io.StringIO()
        writer = csv.DictWriter(
            buffer, fieldnames=["page_number", "table_index", "record_index", *fieldnames]
        )
        writer.writeheader()
        for t in tables:
            writer.writerow({
                "page_number": t["page_number"],
                "table_index": t["table_index"],
                "record_index": t["record_index"],
                **t["fields"],
            })
        buffer.seek(0)
        return StreamingResponse(
            buffer,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename={document_id}_tables.csv"},
        )

    if format != "json":
        raise HTTPException(status_code=400, detail="format must be 'json' or 'csv'")

    return tables


@app.get("/search")
def search(q: str, document_type: str | None = None, top_k: int = 20):
    service = AnalyticsService()
    try:
        return service.search(q, document_type=document_type, top_k=top_k)
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))


@app.get("/analytics/summary")
def get_analytics_summary():
    service = AnalyticsService()
    return service.get_summary()


@app.post("/ask")
def ask_question(request: AskRequest):
    service = AnalyticsService()
    try:
        history = (
            [turn.model_dump() for turn in request.history]
            if request.history
            else None
        )
        return service.ask_grounded(request.question, request.document_ids, history)
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
