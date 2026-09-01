from app.Configuration.DBSession import SessionLocal
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from app.DBModels.document import Document
from app.DBModels.page import Page
from app.Services.ollamaservice import OllamaService
from app.Services.filetype import detect_filetype
from app.Services.exceptions import (
    AlreadyInProgressError,
    PdfPasswordRequiredError,
    UnsupportedFileTypeError,
)
import pymupdf
import pymupdf4llm
import openpyxl
from io import BytesIO
from uuid import UUID

class PageService:

    def _render_excel_pages(self, file_bytes: bytes) -> list[str]:
        workbook = openpyxl.load_workbook(BytesIO(file_bytes), data_only=True)
        pages = []
        for sheet in workbook.worksheets:
            rows = list(sheet.iter_rows(values_only=True))
            if not rows:
                pages.append(f"# {sheet.title}\n\n(empty sheet)")
                continue

            header, *body = rows

            def fmt(row):
                return ["" if v is None else str(v) for v in row]

            lines = [
                f"# {sheet.title}",
                "",
                "| " + " | ".join(fmt(header)) + " |",
                "| " + " | ".join("---" for _ in header) + " |",
            ]
            lines += ["| " + " | ".join(fmt(row)) + " |" for row in body]
            pages.append("\n".join(lines))
        return pages

    def upload_pages(self, document_id: UUID, password: str | None = None):
        session = SessionLocal()

        try:
            document = session.scalar(
                select(Document).where(Document.document_id == document_id)
            )

            if document is None:
                raise ValueError("Document not found")

            detected_filetype = detect_filetype(document.document_bytes, document.document_name)
            if detected_filetype is None:
                raise UnsupportedFileTypeError(
                    "Stored document bytes do not match a supported file type."
                )

            if detected_filetype == "xlsx":
                sheets = self._render_excel_pages(document.document_bytes)
                ollama_service = OllamaService()

                session.execute(
                    delete(Page).where(Page.document_id == document_id)
                )

                document.total_page_number = len(sheets)
                for page_number, markdown in enumerate(sheets, start=1):
                    session.add(Page(
                        document_id=document.document_id,
                        page_number=page_number,
                        page_png=None,
                        page_markdown=markdown,
                        process_stage="MARKDOWN_EXTRACTED",
                        embedding=ollama_service.embed_text(markdown) if markdown.strip() else None,
                    ))
                # Excel sheets are already structured text -- there's no image to
                # send to a vision model, so skip straight past the markdown
                # extraction step entirely.
                document.process_stage = "MARKDOWN_EXTRACTED"
                session.commit()
                return

            pdf = pymupdf.open(stream=document.document_bytes, filetype=detected_filetype)

            try:
                if pdf.needs_pass:
                    if not password:
                        raise PdfPasswordRequiredError(
                            "This PDF is password-protected. Provide a password to continue."
                        )
                    if not pdf.authenticate(password):
                        raise PdfPasswordRequiredError("Incorrect password for this PDF.")

                png_pages = []

                for page in pdf:
                    # 3x zoom (~300 DPI) -- confirmed empirically necessary for
                    # accurate OCR; the default resolution produced readable but
                    # meaningfully wrong text (e.g. "PDF" -> "POF").
                    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(3, 3))
                    png_pages.append(pixmap.tobytes("png"))

            finally:
                pdf.close()

            # Re-running this for a document that already has pages
            # overwrites them instead of erroring on the duplicate
            # (document_id, page_number) primary key.
            session.execute(
                delete(Page).where(Page.document_id == document_id)
            )

            document.total_page_number = len(png_pages)
            for page_number, page_png in enumerate(png_pages, start=1):
                page = Page(
                    document_id=document.document_id,
                    page_number=page_number,
                    page_png=page_png,
                    page_markdown="",
                    process_stage="UPLOADED",
                    )
                session.add(page)
            document.process_stage = "PAGES_CREATED"
            session.commit()
        except:
            session.rollback()
            raise
        finally:
            session.close()
            

    def start_markdown_extraction(self, document_id: UUID) -> None:
        session = SessionLocal()
        try:
            document = session.scalar(
                select(Document).where(Document.document_id == document_id)
            )
            if document is None:
                raise ValueError("Document not found")

            if document.process_stage.endswith("_IN_PROGRESS"):
                raise AlreadyInProgressError(
                    f"Document processing already in progress ({document.process_stage})."
                )

            pages_exist = session.scalar(
                select(Page.document_id).where(Page.document_id == document_id).limit(1)
            )
            if pages_exist is None:
                raise ValueError("No pages found for this document")

            document.process_stage = "MARKDOWN_EXTRACTION_IN_PROGRESS"
            document.process_note = None
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def extract_markdown(self, document_id:UUID):
        session = SessionLocal()

        try:
            ollama_service = OllamaService()
            document = session.scalar(
                select(Document).where(Document.document_id == document_id)
            )

            pages = session.scalars(
                select(Page)
                .where(Page.document_id == document_id)
                .order_by(Page.page_number)
            ).all()

            if not pages:
                raise ValueError("No pages found for this document")

            detected_filetype = detect_filetype(document.document_bytes, document.document_name)
            pdf = pymupdf.open(stream=document.document_bytes, filetype=detected_filetype)
            try:
                md_pages = pymupdf4llm.to_markdown(pdf, page_chunks=True)
            finally:
                # to_markdown() closes the document itself when it goes through
                # the OCR-fallback path (image-only pages), but not the
                # native-text path -- guard against closing twice either way.
                if not pdf.is_closed:
                    pdf.close()

            for page, md_page in zip(pages, md_pages):
                text = md_page["text"]
                page.page_markdown = text
                page.embedding = ollama_service.embed_text(text) if text.strip() else None
                page.process_stage = "MARKDOWN_EXTRACTED"
                session.commit()
            document.process_stage = "MARKDOWN_EXTRACTED"
            session.commit()

        except:
            session.rollback()
            raise

        finally:
            session.close()

    def fetch_pages_by_document_id(self,session:Session ,document_id:UUID):
        pages = session.scalars(
            select(Page)
            .where(Page.document_id == document_id)
            .order_by(Page.page_number)
        ).all()

        if not pages:
            raise ValueError("No pages found for this document")
        return pages

    def get_pages(self, document_id: UUID) -> list[dict]:
        session = SessionLocal()
        try:
            pages = self.fetch_pages_by_document_id(session, document_id)
            return [
                {
                    "document_id": page.document_id,
                    "page_number": page.page_number,
                    "page_markdown": page.page_markdown,
                    "process_stage": page.process_stage,
                    "has_image": page.page_png is not None,
                    "create_date": page.create_date,
                    "update_date": page.update_date,
                }
                for page in pages
            ]
        finally:
            session.close()

    def get_page_image(self, document_id: UUID, page_number: int) -> bytes:
        session = SessionLocal()
        try:
            page = session.scalar(
                select(Page).where(
                    Page.document_id == document_id,
                    Page.page_number == page_number,
                )
            )
            if page is None:
                raise ValueError("Page not found")
            if page.page_png is None:
                raise ValueError("No image available for this page.")
            return page.page_png
        finally:
            session.close()