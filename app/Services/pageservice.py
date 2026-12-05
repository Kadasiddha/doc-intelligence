from app.Configuration.DBSession import SessionLocal
from sqlalchemy import delete, select
from sqlalchemy.orm import Session
from app.DBModels.document import Document
from app.DBModels.page import Page
from app.DBModels.pagetable import PageTable
from app.Services.ollamaservice import OllamaService
from app.Services.tableservice import TableService
from app.Services.imageutil import PADDLE_INFERENCE_LOCK, downscale_for_paddle, temp_png_file
from app.Services.unlimitedocrservice import UnlimitedOCRService
from app.Services.filetype import detect_filetype
from app.Services.exceptions import (
    AlreadyInProgressError,
    InvalidPipelineStateError,
    PdfPasswordRequiredError,
    UnsupportedFileTypeError,
)
import pypdfium2 as pdfium
from paddleocr import PaddleOCR
from PIL import Image
import openpyxl
from io import BytesIO
from uuid import UUID

# 3x render scale -- confirmed empirically necessary for accurate OCR; the
# default resolution produced readable but meaningfully wrong text (e.g.
# "PDF" -> "POF").
RENDER_SCALE = 3


def _ocr_page_text(text_ocr: PaddleOCR, page_png: bytes) -> str:
    page_png = downscale_for_paddle(page_png)
    with temp_png_file(page_png) as img_path:
        with PADDLE_INFERENCE_LOCK:
            result = text_ocr.predict(img_path)

    text_lines = []
    for res in result:
        for line_text, score in zip(res.get("rec_texts", []), res.get("rec_scores", [])):
            if score > 0.85:
                text_lines.append(line_text)
    return "\n".join(text_lines)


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

    def _render_pdf_pages(self, pdf: "pdfium.PdfDocument") -> list[bytes]:
        png_pages = []
        for page in pdf:
            bitmap = page.render(scale=RENDER_SCALE)
            pil_image = bitmap.to_pil()
            buf = BytesIO()
            pil_image.save(buf, format="PNG")
            png_pages.append(buf.getvalue())
            bitmap.close()
            page.close()
        return png_pages

    def _render_image_page(self, file_bytes: bytes) -> bytes:
        with Image.open(BytesIO(file_bytes)) as image:
            buf = BytesIO()
            image.convert("RGB").save(buf, format="PNG")
            return buf.getvalue()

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
                        extraction_method="native",
                        embedding=ollama_service.embed_text(markdown) if markdown.strip() else None,
                    ))
                # Excel sheets are already structured text -- there's no image to
                # OCR, so skip straight past the markdown/table extraction steps.
                document.process_stage = "MARKDOWN_EXTRACTED"
                session.commit()
                return

            if detected_filetype in ("jpeg", "png"):
                png_pages = [self._render_image_page(document.document_bytes)]
            else:
                try:
                    pdf = pdfium.PdfDocument(document.document_bytes, password=password)
                except pdfium.PdfiumError as ex:
                    # pypdfium2 doesn't cleanly distinguish "needs a password" from
                    # "wrong password" from other load failures -- use whether a
                    # password was supplied as the best available signal.
                    if password:
                        raise PdfPasswordRequiredError("Incorrect password for this PDF.") from ex
                    raise PdfPasswordRequiredError(
                        "This PDF is password-protected. Provide a password to continue."
                    ) from ex

                try:
                    png_pages = self._render_pdf_pages(pdf)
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

    def extract_markdown(self, document_id: UUID):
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

            pdf = (
                pdfium.PdfDocument(document.document_bytes)
                if detected_filetype == "pdf"
                else None
            )
            # Lazy -- only initialized if a page actually needs the OCR-fallback
            # path (heavy model load).
            text_ocr: PaddleOCR | None = None

            try:
                native_texts = []
                for index, page in enumerate(pages):
                    native_text = ""
                    if pdf is not None:
                        pdf_page = pdf[index]
                        native_text = pdf_page.get_textpage().get_text_range().strip()
                        pdf_page.close()
                    native_texts.append(native_text)

                scanned_indexes = [i for i, text in enumerate(native_texts) if not text]
                unlimited_ocr = UnlimitedOCRService()
                unlimited_texts = {}
                if scanned_indexes and unlimited_ocr.enabled:
                    parsed_pages = unlimited_ocr.extract_pages(
                        [pages[i].page_png for i in scanned_indexes]
                    )
                    unlimited_texts = dict(zip(scanned_indexes, parsed_pages))

                for index, page in enumerate(pages):
                    native_text = native_texts[index]
                    if native_text:
                        text = native_text
                        method = "native"
                    elif index in unlimited_texts:
                        text = unlimited_texts[index]
                        method = "ocr"
                    else:
                        if text_ocr is None:
                            with PADDLE_INFERENCE_LOCK:
                                text_ocr = PaddleOCR(use_textline_orientation=True, lang="en")
                        text = _ocr_page_text(text_ocr, page.page_png)
                        method = "ocr"

                    page.page_markdown = text
                    page.extraction_method = method
                    page.embedding = ollama_service.embed_text(text) if text.strip() else None
                    page.process_stage = "MARKDOWN_EXTRACTED"
                    session.commit()
            finally:
                if pdf is not None:
                    pdf.close()

            document.process_stage = "MARKDOWN_EXTRACTED"
            session.commit()

        except:
            session.rollback()
            raise

        finally:
            session.close()

    def start_table_extraction(self, document_id: UUID) -> None:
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

            if document.process_stage not in ("MARKDOWN_EXTRACTED", "TABLES_EXTRACTION_FAILED"):
                raise InvalidPipelineStateError(
                    "Table extraction requires markdown extraction to have completed first."
                )

            document.process_stage = "TABLES_EXTRACTION_IN_PROGRESS"
            document.process_note = None
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def extract_tables(self, document_id: UUID):
        session = SessionLocal()

        try:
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

            session.execute(delete(PageTable).where(PageTable.document_id == document_id))
            session.commit()

            # Excel-derived documents have no page image -- nothing to detect
            # tables on; the sheet is already structured markdown.
            pages_with_images = [p for p in pages if p.page_png is not None]

            if pages_with_images:
                table_service = TableService()
                ollama_service = OllamaService()

                for page in pages_with_images:
                    tables = table_service.detect_tables(page.page_png)
                    for table_index, table in enumerate(tables, start=1):
                        records, method, validated = table_service.process_table(table.df)
                        for record_index, record in enumerate(records, start=1):
                            table_text = ", ".join(f"{k}: {v}" for k, v in record.items())
                            session.add(PageTable(
                                document_id=document_id,
                                page_number=page.page_number,
                                table_index=table_index,
                                record_index=record_index,
                                fields=record,
                                table_text=table_text,
                                extraction_method=method,
                                validated=validated,
                                embedding=ollama_service.embed_text(table_text) if table_text.strip() else None,
                            ))
                    session.commit()

            document.process_stage = "TABLES_EXTRACTED"
            session.commit()

            # Best-effort document classification -- never fails the pipeline stage.
            try:
                first_page_text = next((p.page_markdown for p in pages if p.page_markdown.strip()), "")
                if first_page_text:
                    document.document_type = OllamaService().classify_document(first_page_text)
                    session.commit()
            except Exception:
                session.rollback()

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
            page_numbers = [page.page_number for page in pages]
            unvalidated_pages = set(session.scalars(
                select(PageTable.page_number)
                .where(
                    PageTable.document_id == document_id,
                    PageTable.page_number.in_(page_numbers),
                    PageTable.validated.is_(False),
                )
                .distinct()
            ).all())

            return [
                {
                    "document_id": page.document_id,
                    "page_number": page.page_number,
                    "page_markdown": page.page_markdown,
                    "process_stage": page.process_stage,
                    "has_image": page.page_png is not None,
                    "extraction_method": page.extraction_method,
                    "needs_review": page.page_number in unvalidated_pages,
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

    def get_tables(self, document_id: UUID) -> list[dict]:
        session = SessionLocal()
        try:
            tables = session.scalars(
                select(PageTable)
                .where(PageTable.document_id == document_id)
                .order_by(PageTable.page_number, PageTable.table_index, PageTable.record_index)
            ).all()
            if not tables:
                raise ValueError("No tables found for this document")
            return [
                {
                    "document_id": t.document_id,
                    "page_number": t.page_number,
                    "table_index": t.table_index,
                    "record_index": t.record_index,
                    "fields": t.fields,
                    "extraction_method": t.extraction_method,
                    "validated": t.validated,
                }
                for t in tables
            ]
        finally:
            session.close()
